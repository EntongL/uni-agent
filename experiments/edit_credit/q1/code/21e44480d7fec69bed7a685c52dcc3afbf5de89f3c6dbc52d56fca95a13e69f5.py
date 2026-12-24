import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_tril_2d(x_ptr, o_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # x contiguous (M, N) float; o[m, n] = x[m, n] * x[n, m]; rank-2 load.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mask2 = (rm[:, None] < M) & (rn[None, :] < N)
    fwd = tl.load(x_ptr + rm[:, None] * N + rn[None, :], mask=mask2, other=1.0)
    bwd = tl.load(x_ptr + rm[None, :] * N + rn[:, None], mask=mask2, other=1.0)
    out = fwd * bwd
    tl.store(o_ptr + rm[:, None] * N + rn[None, :], out.to(o_ptr.dtype.element_ty), mask=mask2)


@triton.jit
def _prod_k(x_ptr, o_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr):
    # x contiguous (K, M, N); out[m, n] = prod over k of x[k, m, n].
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mask2 = (rm[:, None] < M) & (rn[None, :] < N)
    acc = tl.full((BM, BN), 1.0, tl.float32)
    for k in range(K):
        ptr = x_ptr + k * M * N + rm[:, None] * N + rn[None, :]
        a = tl.load(ptr, mask=mask2, other=1.0)
        acc = tl.where(mask2, acc * a, 1.0)
    tl.store(o_ptr + rm[:, None] * N + rn[None, :], acc.to(o_ptr.dtype.element_ty), mask=mask2)


@triton.jit
def _prod_k_t(x_ptr, o_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr):
    # x contiguous (K, M, N); out[m, n] = prod over k of x[k, n, m].
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mask2 = (rm[:, None] < M) & (rn[None, :] < N)
    acc = tl.full((BM, BN), 1.0, tl.float32)
    for k in range(K):
        ptr = x_ptr + k * M * N + rn[None, :] * N + rm[:, None]
        a = tl.load(ptr, mask=mask2, other=1.0)
        acc = tl.where(mask2, acc * a, 1.0)
    tl.store(o_ptr + rm[:, None] * N + rn[None, :], acc.to(o_ptr.dtype.element_ty), mask=mask2)


def _pw(n):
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
        d = self.dim
        if nd == 1:
            return xd
        if nd == 2:
            M = xd.shape[0]
            N = xd.shape[1]
            out = torch.empty((M, N), dtype=xd.dtype, device=xd.device)
            BM = min(_pw(M), 64)
            BN = min(_pw(N), 64)
            _prod_tril_2d[(triton.cdiv(M, BM), triton.cdiv(N, BN))](xd, out, M, N, BM=BM, BN=BN)
            return out
        K, M, N = xd.shape
        device = xd.device
        if d == 2:
            out = torch.empty((M, N), dtype=xd.dtype, device=device)
            BM = min(_pw(M), 64)
            BN = min(_pw(N), 64)
            _prod_k[(triton.cdiv(M, BM), triton.cdiv(N, BN))](xd, out, M, N, K, BM=BM, BN=BN)
            return out
        if d == 1:
            out = torch.empty((M, K), dtype=xd.dtype, device=device)
            BM = min(_pw(M), 64)
            BN = min(_pw(K), 64)
            _prod_k_t[(triton.cdiv(M, BM), triton.cdiv(K, BN))](xd, out, M, K, N, BM=BM, BN=BN)
            return out
        out = torch.empty((N, M), dtype=xd.dtype, device=device)
        BM = min(_pw(N), 64)
        BN = min(_pw(M), 64)
        _prod_k_t[(triton.cdiv(N, BM), triton.cdiv(M, BN))](xd, out, N, M, K, BM=BM, BN=BN)
        return out


if __name__ == "__main__":
    import torch as _t
    _m = ModelNew(2)
    _x = _t.randn(3, 4, 5)
    _r = _t.prod(_x, dim=2)
    _c = _m(_x)
    print("DIAG_OK", bool(_t.allclose(_c, _r)), tuple(_c.shape), flush=True)
