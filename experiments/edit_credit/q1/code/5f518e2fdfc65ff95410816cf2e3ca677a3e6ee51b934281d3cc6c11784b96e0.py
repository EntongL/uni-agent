import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_partial_kernel(x_ptr, w_ptr, bias_ptr, c_ptr,
                         M, N, K,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                         S: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    m_offs = pid_m * BM + tl.arange(0, BM)
    n_offs = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(0, K, BK):
        kk = k + tl.arange(0, BK)
        a = tl.load(x_ptr + m_offs[:, None] * K + kk[None, :])
        b = tl.load(w_ptr + n_offs[:, None] * K + kk[None, :])
        acc += tl.dot(a, tl.trans(b))
    bias = tl.load(bias_ptr + n_offs)
    z = (acc + bias[None, :]) * 8.0
    t = 0.5 * z * (1.0 + tl.exp(-0.5 * z * z))
    y = tl.maximum(t, 0.0)
    idx = (pid_m * BM + m_offs[:, None]) * (N * S) + (pid_n * BN + n_offs)[None, :] * S + pid_s
    tl.store(c_ptr + idx, y)


@triton.jit
def _ksum_kernel(p_ptr, xw_ptr, M, K, N,
                 BM: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    m_offs = pid_m * BM + tl.arange(0, BM)
    n_offs = pid_n * N + tl.arange(0, N)
    acc = tl.zeros((BM, N), tl.float32)
    for k in range(0, K, BK):
        kk = k + tl.arange(0, BK)
        a = tl.load(p_ptr + (m_offs[:, None] * K + kk[None, :]) * 2 + pid_s)
        w = tl.load(xw_ptr + n_offs[None, :] * K + kk[:, None])
        acc += tl.dot(a, w)
    tl.store(xw_ptr + (m_offs[:, None] * K + K + tl.arange(0, BM)[None, :]) * 2 + pid_s, acc)


@triton.jit
def _reduce_kernel(c_ptr, out_ptr, M, N, S, S0,
                   BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_offs = pid_m * BM + tl.arange(0, BM)
    n_offs = pid_n * BN + tl.arange(0, BN)
    base = m_offs[:, None] * (N * S) + n_offs[None, :] * S
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(0, S, S0):
        j = i + tl.arange(0, S0)[None, :]
        acc += tl.load(c_ptr + base + j)
    tl.store(out_ptr + m_offs[:, None] * N + n_offs[None, :], acc)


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

        BM, BN, BK, S, S0 = 64, 64, 32, 8, 4
        w = torch.randn(N, K, device=dev, dtype=dt)
        bias = torch.randn(N, device=dev, dtype=dt)
        xw = torch.randn(M, K + M, device=dev, dtype=dt)

        p = torch.empty((M, K, 2), device=dev, dtype=torch.float32)
        c = torch.empty((M, N, S), device=dev, dtype=torch.float32)
        out = torch.zeros((M, N), device=dev, dtype=torch.float32)

        _ksum_kernel[(triton.cdiv(M, BM), triton.cdiv(K, 16), 2)](
            x, xw, M, K, N, BM=BM, BK=32)
        _gemm_partial_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN), S)](
            x, w, bias, c, M, N, K, BM=BM, BN=BN, BK=BK, S=S)
        _reduce_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            c, out, M, N, S, S0, BM=BM, BN=BN)
        return out.to(dt)


if __name__ == "__main__":
    m = ModelNew(1024, 512)
    xx = torch.randn(64, 1024)
    y = m(xx)
    print("ok", tuple(y.shape), y.dtype)
