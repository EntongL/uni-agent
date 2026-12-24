import torch
import triton
import triton.language as tl


# x[b, i, j, k] -> out[b, i, j] = prod_k x[b,i,j,k], zeroed above the (i,j) diagonal
@triton.jit
def _prod_tril_batch_kernel(X, OUT, B, M, N, K,
                            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    b = tl.program_id(0)
    pi = tl.program_id(1)
    pj = tl.program_id(2)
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
        offs = ((b * M + ri[:, None, None]) * N + rj[None, :, None]) * K + rk[None, None, :]
        vv = tl.load(X + offs, mask=full, other=1.0)
        vv = tl.where(full, vv, 1.0)
        acc = acc * tl.sum(vv, 2)
    tril = rj[None, :] <= ri[:, None]
    res = tl.where(tril & iok[:, None] & jok[None, :], acc, zero)
    tl.store(OUT + (b * M + ri[:, None]) * N + rj[None, :], res,
             mask=iok[:, None] & jok[None, :])


# x[i, j, k] -> out[i, j] = prod_k x[i,j,k], zeroed above the (i,j) diagonal
@triton.jit
def _prod_tril_3d_kernel(X, OUT, M, N, K,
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
        if x.dim() == 3 and self.dim == 2:
            x = x.contiguous()
            M, N, K = x.shape
            out = torch.empty((M, N), device=x.device, dtype=x.dtype)
            BM, BN, BK = _pow2(M), _pow2(N), _pow2(K)
            _prod_tril_3d_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
                x, out, M, N, K, BM=BM, BN=BN, BK=BK)
            return out
        if x.dim() == 4 and self.dim == 3:
            x = x.contiguous()
            B, M, N, K = x.shape
            out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)
            BM, BN, BK = _pow2(M), _pow2(N), _pow2(K)
            _prod_tril_batch_kernel[(B, triton.cdiv(M, BM), triton.cdiv(N, BN))](
                x, out, B, M, N, K, BM=BM, BN=BN, BK=BK)
            return out
        prod = torch.prod(x, dim=self.dim)
        return torch.tril(prod)
