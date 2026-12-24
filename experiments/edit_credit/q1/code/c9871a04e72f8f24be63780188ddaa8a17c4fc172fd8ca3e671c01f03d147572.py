import torch
import triton
import triton.language as tl


@triton.jit
def _prod_tril_kernel(X, OUT, M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    m_mask = rm < M
    n_mask = rn < N
    # tril of a 2D (M x N) matrix: keep where col (rn) <= row (rm)
    tril = rn[None, :] <= rm[:, None]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty) + 1.0

    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        k_mask = rk < K
        offs = (rm[:, None, None] * N + rn[None, :, None]) * K + rk[None, None, :]
        mask = (m_mask[:, None, None] & n_mask[None, :, None] & k_mask[None, None, :])
        v = tl.load(X + offs, mask=mask, other=1.0)
        acc = acc * tl.sum(v, 2)

    val = tl.where(tril & (m_mask[:, None] & n_mask[None, :]), acc,
                   tl.zeros((BM, BN), dtype=X.dtype.element_ty))
    tl.store(OUT + rm[:, None] * N + rn[None, :], val,
             mask=(m_mask[:, None] & n_mask[None, :]))


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        if x.dim() != 3 or self.dim != 2:
            prod = torch.prod(x, dim=self.dim)
            return torch.tril(prod)

        x = x.contiguous()
        M, N, K = x.shape
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(16, triton.next_power_of_2(M))
        BN = min(16, triton.next_power_of_2(N))
        BK = min(16, triton.next_power_of_2(K))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _prod_tril_kernel[grid](x, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
