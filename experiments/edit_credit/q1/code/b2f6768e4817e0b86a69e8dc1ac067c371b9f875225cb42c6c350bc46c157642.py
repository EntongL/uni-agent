import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra.cuda.libdevice import log1p as _ld_log1p
from triton.language.extra.cuda.libdevice import fmod as _ld_fmod


@triton.jit
def _softplus_fmod_kernel(X, Bias, Out, n_rows, n_cols, TOTAL_N,
                          BLOCK_SIZE: tl.constexpr):
    # flattened program over total elements, launched with 256 programs that
    # loop tiles via stride = num_programs(0) * BLOCK_SIZE
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    row = tl.arange(0, 1)
    # tile base handled by loop below
    tile_elems = npg * BLOCK_SIZE
    i0 = pid * BLOCK_SIZE
    for base in tl.range(0, TOTAL_N, tile_elems):
        offs = base + i0 + tl.arange(0, BLOCK_SIZE)
        mask = offs < TOTAL_N
        col = offs % n_cols
        xb = tl.load(X + offs, mask=mask, other=0.0)
        b = tl.load(Bias + col, mask=mask, other=1.0)
        # softplus default: beta=1, threshold=20
        sp = tl.where(xb > 20.0, xb, _ld_log1p(tl.exp(xb)))
        r = _ld_fmod(sp, b)
        tl.store(Out + offs, r, mask=mask)


_NUM_PROGS = 256


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        TOTAL_N = n_rows * n_cols
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (_NUM_PROGS,)
        _softplus_fmod_kernel[grid](x, self.bias, out, n_rows, n_cols, TOTAL_N,
                                    BLOCK_SIZE=BLOCK_SIZE)
        return out
