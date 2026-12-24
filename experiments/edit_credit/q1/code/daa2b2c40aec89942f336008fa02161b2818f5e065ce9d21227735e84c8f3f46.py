import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    x_ptr, w_ptr, out_ptr,
    C, H, W, HP, WP,
    n_out,
    pad_height, pad_width, value,
    BLOCK_SIZE: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK_SIZE
    num = tl.num_programs(0)
    for base in tl.range(start, n_out, num * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_out

        # decompose padded (b, c, hp, wp) index
        wp = offs % WP
        tmp = offs // WP
        hp = tmp % HP
        tmp = tmp // HP
        c = tmp % C
        b = tmp // C

        hi = hp - pad_height
        wi = wp - pad_width
        in_inner = (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)
        src = ((b * C + c) * H + hi) * W + wi

        a = tl.load(x_ptr + src, mask=mask & in_inner, other=value)
        a = tl.where(in_inner, a, value)
        wv = tl.load(w_ptr + offs, mask=mask)

        # addcmul(a, w, a) = a + w * a
        tl.store(out_ptr + offs, a + wv * a, mask=mask)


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

        n_out = B * C * HP * WP
        BLOCK_SIZE = 1024
        NUM_PROGS = 256

        out = torch.empty((B, C, HP, WP), device=x.device, dtype=x.dtype)
        _pad_addcmul_kernel[(NUM_PROGS,)](
            x, w, out,
            C, H, W, HP, WP,
            n_out,
            self.pad_height, self.pad_width, self.value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
