import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_softmax_kernel(X, T1, OUT,
                        B, M, N,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // M
    m = pid % M
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X + (b * M + m) * N + offs, mask=mask, other=float('-inf'))
    t1 = tl.load(T1 + m * N + offs, mask=mask, other=float('-inf'))

    mm = tl.minimum(x, t1)

    mmax = tl.max(mm, 0)
    e = tl.exp(mm - mmax)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    out = e / s

    tl.store(OUT + (b * M + m) * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shape1, shape2):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(shape1))
        self.tensor2 = nn.Parameter(torch.randn(shape2))

    def forward(self, x):
        x = x.contiguous()
        B, M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _min_softmax_kernel[(B * M,)](x, self.tensor1, out, B, M, N,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out
