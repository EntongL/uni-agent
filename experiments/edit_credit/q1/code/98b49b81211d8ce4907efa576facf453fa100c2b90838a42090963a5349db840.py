import torch
import triton
import triton.language as tl


def _pow2(x):
    p = 1
    while p < int(x):
        p *= 2
    return p


@triton.jit
def _bmm_sum_kernel(X, Y, OUT, M, N, K,
                    MB: tl.constexpr, NB: tl.constexpr, KB: tl.constexpr):
    b = tl.program_id(0)
    m = tl.arange(0, MB)
    n = tl.arange(0, NB)
    k = tl.arange(0, KB)
    xa = tl.load(X + (b * M + m)[:, None] * K + k[None, :])
    yb = tl.load(Y + (b * K + k)[:, None] * N + n[None, :])
    c = tl.dot(xa, yb)            # fp32 acc, one fused dot per (m,n)
    s = tl.sum(c, axis=0)         # [MB] row sums
    s = tl.sum(s, axis=0)         # scalar = sum(C[b])
    tl.store(OUT, s.to(OUT.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2
        MB = _pow2(M)
        NB = _pow2(N)
        KB = _pow2(K)
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _bmm_sum_kernel[(B,)](x, y, out, M, N, K, MB=MB, NB=NB, KB=KB)
        return out
