import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_silu_expm1_kernel(X, W, B, OUT, M, N, K,
                              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0)
        b = tl.load(w_ptrs, mask=offs_n[None, :] < N, other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK

    acc = tl.where(offs_m[:, None] < M, acc, 0.0)
    bias = tl.load(B + offs_n, mask=offs_n < N, other=0.0)
    acc += bias[None, :]

    # silu: y * sigmoid(y) = y / (1 + exp(-y))
    e = tl.exp(-acc)
    silu = acc / (1.0 + e)
    # expm1: exp(x) - 1
    res = tl.exp(silu) - 1.0

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res.to(OUT.dtype.element_ty),
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.in_features
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM, BN, BK = 16, 16, 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_silu_expm1_kernel[grid](
            x, self.linear.weight, self.linear.bias, out, M, N, K,
            BM=BM, BN=BN, BK=BK)
        return out
