import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_silu_linear_expm1(X, W, B, OUT,
                             M, N,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = X + offs_m[:, None] * N + offs_k[None, :]
    w_ptrs = W + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, N, BK):
        x = tl.load(x_ptrs, mask=(offs_m[:, None] < M) & ((k + offs_k[None, :]) < N), other=0.0)
        w = tl.load(w_ptrs, mask=((k + offs_k[:, None]) < N) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(x, w)
        x_ptrs += BK
        w_ptrs += BK * N

    b = tl.load(B + offs_n, mask=offs_n < N, other=0.0)
    y = acc + b[None, :]

    silu = y * tl.sigmoid(y)
    out = tl.exp(silu - 1.0)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        w = torch.randn(in_features, in_features, dtype=torch.float32) / (in_features ** 0.5)
        b = torch.randn(in_features, dtype=torch.float32) * 0.1
        self.register_buffer("weight", w)
        self.register_buffer("bias", b)

    def forward(self, x):
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(N), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_silu_linear_expm1[grid](x, self.weight, self.bias, out, M, N, BM=BM, BN=BN, BK=BK)
        return out
