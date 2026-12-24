import torch
import triton
import triton.language as tl


@triton.jit
def _prod_tril_kernel(
    X, Y,
    S0, S1, K,
    M, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty) + 1
    for kb in tl.range(0, K, BK):
        offs_k = kb + tl.arange(0, BK)
        k_mask = offs_k < K
        offs_2d = (offs_m[:, None] * S0 + offs_n[None, :] * S1 + offs_k[None, None])
        x = tl.load(X + offs_2d, mask=(m_mask[:, None] & n_mask[None, :] & k_mask[None, :]), other=1.0)
        acc = acc * x

    keep = (offs_m[:, None] >= offs_n[None, :]) & m_mask[:, None] & n_mask[None, :]
    acc = tl.where(keep, acc, 0.0)

    Yoff = (offs_m[:, None] * N + offs_n[None, :])
    tl.store(Y + Yoff, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        if x.dim() == 2:
            M, N = x.shape
            K = 1
            S0 = N
            S1 = 1
        else:
            M, N, K = x.shape
            S0 = N * K
            S1 = K
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM, BN, BK = 16, 16, 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _prod_tril_kernel[grid](x, out, S0, S1, K, M, N, BM=BM, BN=BN, BK=BK)
        return out
