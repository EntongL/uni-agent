import torch
import triton
import triton.language as tl


@triton.jit
def _maxlog2_kernel(X, Out,
                    M, N, C, K,
                    Mstride, Nstride, Cstride, Kstride,
                    BM: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = tl.arange(0, BM)
    offs_k = pid_k * BK + tl.arange(0, BK)

    # c is the max-reduction dim (input dim=1) and also an output dim; loop over it.
    # Each iteration loads a contiguous (BM, BK) tile in k, reduces over m, stores to (c, n, k).
    for c in tl.range(0, C):
        addr = (offs_m[:, None] * Mstride
                + pid_n * Nstride
                + c * Cstride
                + offs_k[None, :] * Kstride)
        x = tl.load(X + addr)
        x = tl.max(x, axis=0)        # over m -> (BK,)
        r = tl.log2(x)
        # out (m=0, c, n, k): c-stride K, n-stride C*K, k-stride 1
        out_addr = c * K + pid_n * (C * K) + offs_k
        tl.store(Out + out_addr, r)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N, C, K = x.shape
        out = torch.empty((M, 1, C, K), dtype=x.dtype, device=x.device)

        # BM == M and BK == K so every lane is a real element (no masking / no NaNs).
        BM = M
        BK = K

        Mstride = N * C * K
        Nstride = C * K
        Cstride = K
        Kstride = 1

        grid = (N, 1)
        _maxlog2_kernel[grid](x, out, M, N, C, K,
                              Mstride, Nstride, Cstride, Kstride,
                              BM=BM, BK=BK)
        return out
