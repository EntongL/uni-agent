import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zero_rows_kernel(out_ptr, n_rows, W, C, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0)
    offs = base * W * C + tl.arange(0, BLOCK_SIZE)
    tl.store(out_ptr + offs, tl.zeros((BLOCK_SIZE,), tl.float32), mask=offs < n_rows * W * C)


@triton.jit
def _fuse_pad_ln_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    C, W, H,
    pad_l, pad_r, pad_t, pad_b,
    Wp, Hp,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    r = row % C
    col = row // C

    w = (col - pad_l)
    h = (r - pad_t)
    inside = (w >= 0) & (w < W) & (h >= 0) & (h < H)

    b = row // (C * Wp)
    c = row % C

    offs = tl.arange(0, BLOCK_SIZE)

    # ---- statistics of the row, computed on the fly from x (zeros contribute 0) ----
    mean = 0.0
    m2 = 0.0
    for start in range(0, Wp, BLOCK_SIZE):
        idx = start + offs
        m = idx < Wp
        xi = tl.load(x_ptr + ((b * C + c) * W + w) * H + h, mask=(m & inside), other=0.0)
        xi = tl.where(m, xi, 0.0)
        mean += tl.sum(xi)
        m2 += tl.sum(xi * xi)
    mean = mean / Wp
    var = m2 / Wp - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    wt = tl.load(weight_ptr + c)
    bs = tl.load(bias_ptr + c)

    # ---- write the row (pad columns stay 0) ----
    for start in range(0, Wp, BLOCK_SIZE):
        idx = start + offs
        m = idx < Wp
        xi = tl.load(x_ptr + ((b * C + c) * W + w) * H + h, mask=(m & inside), other=0.0)
        xi = tl.where(m, xi, 0.0)
        yi = (xi - mean) * rstd * wt + bs
        yi = tl.where(m & inside, yi, tl.zeros((BLOCK_SIZE,), tl.float32))
        tl.store(out_ptr + row * Wp + idx, yi, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = tuple(padding)
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        B, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self.padding
        Wp = W + pad_l + pad_r
        Hp = H + pad_t + pad_b
        out = torch.empty((B, C, Hp, Wp), device=x.device, dtype=x.dtype)

        block = 128
        while block > Wp:
            block = block // 2
        if block < 16:
            block = 16

        total_rows = B * C * Wp * Hp
        _fuse_pad_ln_kernel[(total_rows,)](
            x, out, self.weight, self.bias,
            C, W, H,
            pad_l, pad_r, pad_t, pad_b,
            Wp, Hp,
            BLOCK_SIZE=block,
        )
        return out
