import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _scatter_pad_kernel(
    x_ptr, pad_ptr,
    C, H, W, HP, WP,
    n_src,
    pad_height, pad_width,
    BLOCK_SIZE: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK_SIZE
    num = tl.num_programs(0)
    for base in tl.range(start, n_src, num * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_src

        # decompose source index into (b, c, hi, wi)
        wi = offs % W
        tmp = offs // W
        hi = tmp % H
        tmp = tmp // H
        c = tmp % C
        b = tmp // C

        v = tl.load(x_ptr + offs, mask=mask)
        # destination offset in the padded (b, c, hp, wp) tensor
        dst = ((b * C + c) * HP + (hi + pad_height)) * WP + (wi + pad_width)
        tl.store(pad_ptr + dst, v, mask=mask)


@triton.jit
def _addcmul_kernel(
    pad_ptr, w_ptr, out_ptr,
    n_pad,
    BLOCK_SIZE: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK_SIZE
    num = tl.num_programs(0)
    for base in tl.range(start, n_pad, num * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_pad
        a = tl.load(pad_ptr + offs, mask=mask)
        b = tl.load(w_ptr + offs, mask=mask)
        # addcmul(a, b, a) = a + b * a
        tl.store(out_ptr + offs, a + b * a, mask=mask)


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

        # dense padded buffer filled with the pad value (no masked loads)
        pad = torch.full((B, C, HP, WP), self.value, device=x.device, dtype=x.dtype)

        n_src = B * C * H * W
        n_pad = B * C * HP * WP
        BLOCK_SIZE = 1024
        NUM_PROGS = 256

        _scatter_pad_kernel[(NUM_PROGS,)](
            x, pad,
            C, H, W, HP, WP,
            n_src,
            self.pad_height, self.pad_width,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        out = torch.empty_like(pad)
        _addcmul_kernel[(NUM_PROGS,)](
            pad, w, out,
            n_pad,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
