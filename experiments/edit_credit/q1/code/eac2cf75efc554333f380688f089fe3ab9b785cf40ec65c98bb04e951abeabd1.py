import torch
import triton
import triton.language as tl


@triton.jit
def _store_u(base, cnt, mask):
    tl.store(base + cnt * 0, cnt, mask=mask)


@triton.jit
def _k_el(X, Y, OF, B, M, N, K, O3B, O3M, O3N,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    pb = tl.program_id(2)
    om = pm * BM + tl.arange(0, BM)
    on = pn * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    xb = X + pb * M * K
    yb = Y + pb * K * N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BK)):
        a = tl.load(xb + om[:, None] * K + ok[None, :],
                    mask=(om[:, None] < M) & (ok[None, :] < K), other=0.0)
        b = tl.load(yb + ok[:, None] * N + on[None, :],
                    mask=(ok[:, None] < K) & (on[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
    nz = (acc != 0.0).to(tl.int32)
    base = OF + pb * O3B + om[:, None] * O3M + on[None, :] * O3N
    _store_u(base, nz, (om[:, None] < M) & (on[None, :] < N))


@triton.jit
def _k_d1(X, Y, OF, B, M, N, K, O1B, O1N,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    pb = tl.program_id(2)
    om = pm * BM + tl.arange(0, BM)
    on = pn * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    xb = X + pb * M * K
    yb = Y + pb * K * N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BK)):
        a = tl.load(xb + om[:, None] * K + ok[None, :],
                    mask=(om[:, None] < M) & (ok[None, :] < K), other=0.0)
        b = tl.load(yb + ok[:, None] * N + on[None, :],
                    mask=(ok[:, None] < K) & (on[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
    nz = (acc != 0.0).to(tl.int32)
    cnt1 = tl.sum(nz, 0)
    cnt1e = tl.broadcast_to(cnt1[None, :], (BM, BN))
    base = OF + pb * O1B + on[None, :] * O1N
    _store_u(base, cnt1e, (om[:, None] < M) & (on[None, :] < N))


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        D = self.dim
        if D < 0:
            D = 3 + D
        B = max(1, B)
        M = max(1, M)
        K = max(1, K)
        N = max(1, N)

        def _p2(v):
            p = 1
            while p < v:
                p = p * 2
            return p

        BM = _p2(M)
        BN = _p2(N)
        BK = _p2(K)
        of = torch.zeros((B, M, N), dtype=torch.int64, device=x.device)
        m1 = triton.cdiv(M, BM)
        n1 = triton.cdiv(N, BN)
        if D == 1:
            out = of.permute(0, 2, 1).reshape(B, N).contiguous()
            _k_d1[(m1, n1, B)](x, y, of, B, M, N, K, N, 1, BM=BM, BN=BN, BK=BK)
            return out
        out = of.reshape(B, M, N)
        _k_el[(m1, n1, B)](x, y, of, B, M, N, K, M * N, N, 1, BM=BM, BN=BN, BK=BK)
        return out
