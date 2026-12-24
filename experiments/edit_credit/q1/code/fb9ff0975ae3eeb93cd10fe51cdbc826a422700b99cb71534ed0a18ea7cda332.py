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

    # clamp source indices so every lane stays in-bounds (no OOB on masked lanes)
    hp_c = tl.maximum(hp_idx, 0)
    wp_c = tl.maximum(wp_idx, 0)
    hp_c = tl.minimum(hp_c, H - 1)
    wp_c = tl.minimum(wp_c, W - 1)

    src_off = ((b * C + c) * H + hp_c) * W + wp_c
    x_val = tl.load(x_ptr + src_off)
    # pad value (0.0 for this operator) where outside the source, x_val otherwise
    padded = tl.where(inside, x_val, 0.0)
    # general pad value: keep the loaded value where inside, else the fill value
    padded = tl.where(inside, padded, value)

    w_val = tl.load(w_ptr + offs)
    # addcmul(padded, weight, padded) = padded + weight * padded
    tl.store(out_ptr + offs, padded + w_val * padded)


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
