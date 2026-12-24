import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    x_ptr, w_ptr, out_ptr,
    C, H, W, HP, WP,
    pad_height, pad_width,
    value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # decompose flattened padded index into (b, c, hp, wp)
    wp = offs % WP
    tmp = offs // WP
    hp = tmp % HP
    tmp = tmp // HP
    c = tmp % C
    b = tmp // C

    hp_idx = hp - pad_height
    wp_idx = wp - pad_width

    inside = (hp_idx >= 0) & (hp_idx < H) & (wp_idx >= 0) & (wp_idx < W)

    # source linear index in x: b*H*W + c*H*W + hp_idx*W + wp_idx
    src_off = ((b * C + c) * H + hp_idx) * W + wp_idx
    x_val = tl.load(x_ptr + src_off, mask=inside, other=0.0)

    # padded = x_val where inside, else value (x_val is already 0 where masked)
    is_pad = 1.0 - inside.to(tl.float32)
    padded = x_val + is_pad * value

    w_val = tl.load(w_ptr + offs)
    out = padded + w_val * padded
    tl.store(out_ptr + offs, out)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.input_shape = input_shape
        self.weight_shape = weight_shape

    def forward(self, x):
        B, C, H, W = x.shape
        HP = H + 2 * self.pad_height
        WP = W + 2 * self.pad_width
        x = x.contiguous()
        w = self.weight.contiguous()
        out = torch.empty((B, C, HP, WP), device=x.device, dtype=x.dtype)
        total = B * C * HP * WP
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_addcmul_kernel[grid](
            x, w, out,
            C, H, W, HP, WP,
            self.pad_height, self.pad_width,
            self.value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
