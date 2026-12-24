import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_softmax_kernel(X, T1, OUT,
                        B, M, N,
                        BLOCK_SIZE: tl.constexpr):
    # one program per (b, n); softmax over the M (dim=1) axis
    pid = tl.program_id(0)
    n = pid % N
    b = pid // N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    # x[b, m, n]  ->  base = b * (M*N) + n, stride over m is N
    x = tl.load(X + b * (M * N) + offs * N + n, mask=mask, other=float('-inf'))
    # t1[m, n]    ->  base = n, stride over m is N
    t1 = tl.load(T1 + offs * N + n, mask=mask, other=float('-inf'))

    mm = tl.minimum(x, t1)

    mmax = tl.max(mm, 0)
    e = tl.exp(mm - mmax)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    out = e / s

    tl.store(OUT + b * (M * N) + offs * N + n, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shape1, shape2):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(shape1))
        self.tensor2 = nn.Parameter(torch.randn(shape2))

    def forward(self, x):
        x = x.contiguous()
        B, M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(M)
        _min_softmax_kernel[(B * N,)](x, self.tensor1, out, B, M, N,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out
