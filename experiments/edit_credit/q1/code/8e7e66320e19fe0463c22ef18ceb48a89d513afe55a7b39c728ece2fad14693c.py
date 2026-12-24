import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_softmax_kernel(X, T1, OUT,
                        B, M, N,
                        BM: tl.constexpr, BN: tl.constexpr):
    b = tl.program_id(0)

    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    # x[b, m, n] contiguous 2D tile
    x = tl.load(X + b * (M * N) + offs_m[:, None] * N + offs_n[None, :],
                mask=mask2d, other=float('-inf'))
    # t1[m, n] broadcast over the batch row
    t1 = tl.load(T1 + offs_m[:, None] * N + offs_n[None, :],
                 mask=mask2d, other=float('-inf'))

    mm = tl.minimum(x, t1)

    # softmax along the M axis (axis 0 of the 2D tile)
    mmax = tl.max(mm, 0)  # shape [BN]
    e = tl.exp(mm - mmax[None, :])
    e = tl.where(mask2d, e, 0.0)
    s = tl.sum(e, 0)  # shape [BN]
    out = e / s[None, :]

    tl.store(OUT + b * (M * N) + offs_m[:, None] * N + offs_n[None, :],
             out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, shape1, shape2):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(shape1))
        self.tensor2 = nn.Parameter(torch.randn(shape2))

    def forward(self, x):
        x = x.contiguous()
        B, M, N = x.shape
        out = torch.empty_like(x)
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        _min_softmax_kernel[(B,)](x, self.tensor1, out, B, M, N,
                                  BM=BM, BN=BN)
        return out
