import torch
import triton
import triton.language as tl


@triton.jit
def _maxlog2_kernel(X, Out,
                    M, N, C, K,
                    Mstride, Nstride, Cstride, Kstride,
                    BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_k = pid_k * BK + tl.arange(0, BK)
    kmask = offs_k < K
    NEG = float('-inf')

    base_n = pid_n * Nstride

    # c is the max-reduction dim (input dim=1) and also an output dim.
    # For each c, reduce over m (input dim=0) of the contiguous k-vector, then log2.
    for c in tl.range(0, C):
        cbase = base_n + c * Cstride
        acc = tl.full((BK,), NEG, dtype=tl.float32)
        for m in tl.range(0, M):
            addr = cbase + m * Mstride + offs_k
            v = tl.load(X + addr, mask=kmask, other=NEG)
            acc = tl.maximum(acc, v)
        r = tl.log2(acc)
        # out (m=0, c, n, k): c-stride K, n-stride C*K, k-stride 1
        out_addr = c * K + pid_n * (C * K) + offs_k
        tl.store(Out + out_addr, r, mask=kmask)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N, C, K = x.shape
        out = torch.empty((M, 1, C, K), dtype=x.dtype, device=x.device)

        BK = min(_next_pow2(K), 128)

        Mstride = N * C * K
        Nstride = C * K
        Cstride = K
        Kstride = 1

        grid = (N, triton.cdiv(K, BK))
        _maxlog2_kernel[grid](x, out, M, N, C, K,
                              Mstride, Nstride, Cstride, Kstride,
                              BK=BK)
        return out
