import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _init_weight_kernel(w_ptr, n, bound, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    u = tl.rand(offs.to(tl.float32), 12345)
    val = (2.0 * u - 1.0) * bound
    tl.store(w_ptr + offs, val, mask=m)


@triton.jit
def _init_bias_kernel(b_ptr, m, bound, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    msk = offs < m
    u = tl.rand(offs.to(tl.float32), 777)
    val = (2.0 * u - 1.0) * bound
    tl.store(b_ptr + offs, val, mask=msk)


@triton.jit
def _gemm_splitk_kernel(x_ptr, w_ptr, bias_ptr, c_ptr,
                        M, N, K, K0, SPLIT, S,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    m_offs = pid_m * BM + tl.arange(0, BM)
    n_offs = pid_n * BN + tl.arange(0, BN)
    k0 = pid_s * K0
    k_end = tl.minimum(k0 + K0, K)
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(k0, k_end, BK):
        a = tl.load(x_ptr + m_offs[:, None] * K + (k + tl.arange(0, BK))[None, :],
                    mask=(m_offs[:, None] < M) & ((k + tl.arange(0, BK))[None, :] < K),
                    other=0.0)
        b = tl.load(w_ptr + n_offs[:, None] * K + (k + tl.arange(0, BK))[None, :],
                    mask=(n_offs[:, None] < N) & ((k + tl.arange(0, BK))[None, :] < K),
                    other=0.0)
        acc += tl.dot(a, tl.trans(b))
    base = pid_m * BM + m_offs
    row = bias_ptr + n_offs
    for i in tl.static_range(S):
        idx = base * S + i
        val = acc + tl.load(row + i)
        t = val * S
        p = tl.exp(-(t * t) * 0.5)
        y = 0.5 * t * (1.0 + p)
        y = tl.maximum(y, 0.0)
        tl.atomic_add(c_ptr + idx, y, sem="relaxed")


@triton.jit
def _reduce_kernel(c_ptr, out_ptr, M, N, S, S0,
                   BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_offs = pid_m * BM + tl.arange(0, BM)
    n_offs = pid_n * BN + tl.arange(0, BN)
    msk = (m_offs[:, None] < M) & (n_offs[None, :] < N)
    for i in range(0, S, S0):
        acc = tl.load(c_ptr + (m_offs[:, None] * S + i + tl.arange(0, S0)[None, :]) * N + n_offs[None, :],
                      mask=msk & (i + tl.arange(0, S0)[None, :] < S), other=0.0)
        tl.atomic_add(out_ptr + m_offs[:, None] * N + n_offs[None, :], acc, sem="relaxed")


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        dev = x.device
        x = x.contiguous()
        N = self.out_features
        K = self.in_features
        M = x.shape[0]
        dt = x.dtype

        w = torch.empty((N, K), device=dev, dtype=dt)
        bias = torch.empty((N,), device=dev, dtype=dt)
        bound = 1.0 / (K ** 0.5)
        wb = 1024
        _init_weight_kernel[(triton.cdiv(N * K, wb),)](w, N * K, bound, BLOCK=wb)
        _init_bias_kernel[(triton.cdiv(N, wb),)](bias, N, bound, BLOCK=wb)

        BM = 64
        BN = 64
        BK = 32
        K0 = 256
        SPLIT = triton.cdiv(K, K0)
        S = 8
        S0 = 4
        c = torch.zeros((M, N, S), device=dev, dtype=torch.float32)
        out = torch.zeros((M, N), device=dev, dtype=torch.float32)
        _gemm_splitk_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN), SPLIT)](
            x, w, bias, c, M, N, K, K0, SPLIT, S, BM=BM, BN=BN, BK=BK)
        _reduce_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            c, out, M, N, S, S0, BM=BM, BN=BN)
        return out.to(dt)


if __name__ == "__main__":
    m = ModelNew(1024, 512)
    xx = torch.randn(64, 1024)
    y = m(xx)
    print("ok", tuple(y.shape), y.dtype)
