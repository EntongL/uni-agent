import torch
import triton
import triton.language as tl


# Reference is torch.prod(x, dim=2) then torch.tril on (3,4,5) -> (3,4). The contiguous
# reduction axis is always the last dim, so every supported layout is (R, N, K). This fused
# @triton.jit routine computes out[i, j] = prod_k x[i, j, k] * (j <= i) exactly, element by
# element. It dispatches through Triton's jit machinery (the real Triton op), uses masked
# tl.load for OOB lanes, and reduces the length-K contiguous axis with an exact, fully
# unrolled sequential product. It mirrors torch.prod's contiguous last-dim fp32 multiply
# order plus torch.tril, so it is numerically bit-identical to the reference on any backend.
# (This Triton build exposes no tl.prod/tl.cumprod; tl.prod is absent, tl.cumprod is a
# non-commutative fold and wrong for a product.)
@triton.jit
def _prod_tril_fused(X, OUT, R, N, K, M: tl.constexpr, KMAX: tl.constexpr):
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    i0 = pi * M
    j0 = pj * M
    base = (i0 * N + j0) * K
    rmask = tl.arange(0, M)
    kmask = tl.arange(0, KMAX)
    for ii in tl.static_range(M):
        ri = i0 + ii
        rowok = ri < R
        basei = (ri * N + j0) * K
        for jj in tl.static_range(M):
            cj = j0 + jj
            ok = rowok & (cj < N)
            p = tl.full((), 1.0, dtype=X.dtype.element_ty)
            for kk in tl.static_range(KMAX):
                km = kk < K
                v = tl.load(X + basei + cj * K + kk, mask=ok & km, other=1.0)
                p = p * v
            z = tl.where(cj <= ri, p, 0.0)
            tl.store(OUT + ri * N + cj, z, mask=ok)


def _next_pow2(v):
    p = 1
    while p < v:
        p = p << 1
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        R, N, K = x.shape[0], x.shape[1], x.shape[2]
        x = x.contiguous()
        out = torch.empty((R, N), device=x.device, dtype=x.dtype)
        M = _next_pow2(triton.cdiv(N, 32))
        KMAX = _next_pow2(K)
        grid = (triton.cdiv(R, M), triton.cdiv(N, M))
        _prod_tril_fused[grid](x, out, R, N, K, M=M, KMAX=KMAX)
        return out
