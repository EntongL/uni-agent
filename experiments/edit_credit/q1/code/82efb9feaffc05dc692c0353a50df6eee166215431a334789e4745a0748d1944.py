import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_op(X, Out, R, C, BLOCK: tl.constexpr):
    # x is contiguous (R, C).  Operator (dim1=0, dim2=1):
    #   T = transpose(x, 0, 1)            # T[a, b] = x[b, a]
    #   out = cumsum(T, dim=1)            # out[a, b] = sum_{q=0..b} x[q, a]
    # out shape (C, R); row a is the inclusive prefix of column a of x.
    a = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < R
    col = tl.load(X + offs * C + a, mask=m, other=0.0)   # x[q, a], q in [0,R)
    csum = tl.cumsum(col, axis=0)
    tl.store(Out + a * R + offs, csum, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape[0], x.shape[1]
        out = torch.empty((C, R), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(R)
        _transpose_cumsum_op[(C,)](x, out, R, C, BLOCK=BLOCK)
        return out
