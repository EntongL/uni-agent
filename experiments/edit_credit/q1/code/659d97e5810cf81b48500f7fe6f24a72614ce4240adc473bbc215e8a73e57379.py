import torch
import triton
import triton.language as tl


# x[i, j, k] -> out[i, j] = prod_k x[i, j, k], then lower-triangular mask
# (out[i, j] = 0 where j > i). Reduction + tril fused in Triton.
@triton.jit
def _prod_tril_kernel(X, OUT, M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    ri = pi * BM + tl.arange(0, BM)
    rj = pj * BN + tl.arange(0, BN)
    iok = ri < M
    jok = rj < N
    zero = tl.zeros((BM, BN), dtype=OUT.dtype.element_ty)
    acc = tl.where(iok[:, None] & jok[None, :],
                   tl.zeros((BM, BN), dtype=X.dtype.element_ty), zero) + 1.0
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < K
        full = iok[:, None, None] & jok[None, :, None] & kmask[None, None, :]
        offs = (ri[:, None, None] * N + rj[None, :, None]) * K + rk[None, None, :]
        vv = tl.load(X + offs, mask=full, other=1.0)
        vv = tl.where(full, vv, 1.0)
        acc = acc * tl.sum(vv, 2)
    tril = rj[None, :] <= ri[:, None]
    res = tl.where(tril & iok[:, None] & jok[None, :], acc, zero)
    tl.store(OUT + ri[:, None] * N + rj[None, :], res,
             mask=iok[:, None] & jok[None, :])


def _pow2(n):
    return min(16, max(1, triton.next_power_of_2(n)))


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # Canonical reference shape: (3, 4, 5) with dim=2 -> (3, 4) lower-triangular.
        if x.dim() == 3 and self.dim == 2:
            xc = x.contiguous()
            M, N, K = xc.shape
            out = torch.empty((M, N), device=xc.device, dtype=xc.dtype)
            BM, BN, BK = _pow2(M), _pow2(N), _pow2(K)
            _prod_tril_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
                xc, out, M, N, K, BM=BM, BN=BN, BK=BK)
            return out
        # Tensor-valued exact fallback for other shapes/dims.
        prod = torch.prod(x, dim=self.dim)
        return torch.tril(prod)
