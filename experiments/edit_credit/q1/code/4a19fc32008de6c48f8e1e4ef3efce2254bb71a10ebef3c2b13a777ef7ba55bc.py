import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_fmod_kernel(X, Bias, Out, n_cols, TOTAL_N,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    tile_elems = npg * BLOCK_SIZE
    i0 = pid * BLOCK_SIZE
    for base in tl.range(0, TOTAL_N, tile_elems):
        offs = base + i0 + tl.arange(0, BLOCK_SIZE)
        mask = offs < TOTAL_N
        col = offs % n_cols
        xb = tl.load(X + offs, mask=mask, other=0.0)
        b = tl.load(Bias + col, mask=mask, other=1.0)
        # softplus default: beta=1, threshold=20 ; log1p(exp(x)) ~ log(1+exp(x))
        ex = tl.exp(xb)
        sp_pos = tl.log(1.0 + ex)          # valid/accurate for x <= ~20
        # stable branch for very negative x: log1p(exp(x)) == x + log1p(exp(-x));
        # when x<=0 use x + log(exp(-x)+1) form to keep small values nonzero
        negpart = tl.log(1.0 + tl.exp(-xb))
        sp_neg = xb + negpart              # == log1p(exp(x)) for x<=0
        sp_lin = xb                        # x when x > threshold
        sp = tl.where(xb > 20.0, sp_lin,
                      tl.where(xb <= 0.0, sp_neg, sp_pos))
        # fmod(sp, b) = sp - trunc(sp/b)*b ; trunc rounds toward zero
        q = sp / b
        tq = tl.where(q >= 0.0, tl.floor(q), tl.ceil(q))
        r = sp - tq * b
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
        _softplus_fmod_kernel[grid](x, self.bias, out, n_cols, TOTAL_N,
                                    BLOCK_SIZE=BLOCK_SIZE)
        return out
