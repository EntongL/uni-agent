import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_leaky_relu_kernel(X, OUT, NEG_SLOPE, N,
                               BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    xp = X + row.to(tl.int64) * N + cols
    xv = tl.load(xp, mask=mask, other=float('-inf')).to(tl.float32)
    m = tl.max(xv, 0)
    e = tl.exp(xv - m)
    denom = tl.sum(e, 0)
    smax = e / denom
    leaky = tl.where(smax > 0.0, smax, NEG_SLOPE * smax)
    op = OUT + row.to(tl.int64) * N + cols
    tl.store(op, leaky.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, negative_slope):
        super().__init__()
        self.input_size = input_size
        self.negative_slope = float(negative_slope)

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_N = max(16, triton.next_power_of_2(N))
        _softmax_leaky_relu_kernel[(M,)](x, out, self.negative_slope, N,
                                         BLOCK_N=BLOCK_N)
        return out
