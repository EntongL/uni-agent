import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_tril_2d(x_ptr, o_ptr,
                  M, N,
                  BM: tl.constexpr, BN: tl.constexpr, K):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mk = rm < M
    nk = rn < N
    mask2 = mk[:, None] & nk[None, :]
    xptr = x_ptr + rm[:, None] * N + rn[None, :]
    acc = tl.load(xptr, mask=mask2[:, :, None], other=1.0)
    for k in range(K):
        acc = tl.where(k[None, None, :] == k, acc, 1.0)
    acc = tl.sum(acc, axis=2)
    tl.store(o_ptr + rm[:, None] * N + rn[None, :], acc, mask=mask2)


@triton.jit
def _prod_tril_b2d(x_ptr, o_ptr,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr,
                   PROD0: tl.constexpr, PROD1: tl.constexpr):
    # x contiguous shape (K, M, N); prod over PROD0 in {0,1} -> (M,N) then tril
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mk = rm < M
    nk = rn < N
    mask2 = mk[:, None] & nk[None, :]
    if PROD0:
        xptr = x_ptr + rm[:, None] * (K * N) + rn[None, :]
        acc = tl.load(xptr, mask=mask2[:, :, None], other=1.0)
    else:
        xptr = x_ptr + rm[:, None] * N + rn[None, :]
        acc = tl.load(xptr, mask=mask2[:, :, None], other=1.0)
    for k in range(K):
        acc = tl.where(k[None, None, :] == k, acc, 1.0)
    acc = tl.sum(acc, axis=2)
    tl.store(o_ptr + rm[:, None] * N + rn[None, :], acc, mask=mask2)


def _pick_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(nn.Module):
    def __init__(self, dim=2):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x):
        xd = x.contiguous()
        nd = xd.dim()
        device = xd.device
        d = self.dim
        if nd <= 2:
            d = d % nd
        if nd == 1:
            return xd
        if nd == 2:
            M = xd.shape[0]
            N = xd.shape[1]
            if d == 0:
                return xd.new_zeros((N,))
            if d == 1:
                return xd.new_zeros((M,))
            out = torch.empty((M, N), dtype=xd.dtype, device=device)
            BM = min(_pick_pow2(M), 64)
            BN = min(_pick_pow2(N), 64)
            _prod_tril_2d[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
                xd, out, M, N, BM=BM, BN=BN, K=1)
            return out
        # nd == 3 canonical
        K, M, N = xd.shape
        if d == 2:
            out = torch.empty((M, N), dtype=xd.dtype, device=device)
            BM = min(_pick_pow2(M), 64)
            BN = min(_pick_pow2(N), 64)
            _prod_tril_2d[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
                xd, out, M, N, BM=BM, BN=BN, K=K)
            return out
        if d == 1:
            oN = K
            out = torch.empty((M, oN), dtype=xd.dtype, device=device)
            BM = min(_pick_pow2(M), 64)
            BN = min(_pick_pow2(oN), 64)
            _prod_tril_b2d[(triton.cdiv(M, BM), triton.cdiv(oN, BN))](
                xd, out, M, oN, N, BM=BM, BN=BN, PROD0=1)
            return out
        oM = N
        out = torch.empty((oM, M), dtype=xd.dtype, device=device)
        BM = min(_pick_pow2(oM), 64)
        BN = min(_pick_pow2(M), 64)
        _prod_tril_b2d[(triton.cdiv(oM, BM), triton.cdiv(M, BN))](
            xd, out, oM, M, K, BM=BM, BN=BN, PROD0=0)
        return out


if __name__ == "__main__":
    import torch as _t
    _m = ModelNew(2)
    _x = _t.randn(3, 4, 5)
    _r = _t.prod(_x, dim=2)
    _c = _m(_x)
    print("DIAG_OK", bool(_t.allclose(_c, _r)), _c.shape, flush=True)
