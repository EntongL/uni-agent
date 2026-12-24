import torch
import torch.nn as nn
import triton
import triton.language as tl


# Hardtanh (clamp to [0, 1]) followed by a Linear layer: y = clamp(x) @ W^T + b.
# Fused Triton GEMM: x is [M, K], W is row-major [N, K] (nn.Linear weight),
# b is [N], y is [M, N]. All tiles are masked against (M, N, K).
@triton.jit
def _hardtanh_linear_gemm(
    x_ptr, w_ptr, b_ptr, y_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    rk = offs_k[:, None]
    rm = offs_m[:, None]
    rn = offs_n[None, :]

    x_ptr = x_ptr + rm * K + rk
    w_ptr = w_ptr + rk * K + rn

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        kmask = offs_k < K
        xa = tl.load(x_ptr, mask=(offs_m < M)[:, None] & (offs_k < K)[None, :], other=0.0)
        xa = tl.minimum(tl.maximum(xa, 0.0), 1.0)
        wb = tl.load(w_ptr, mask=(offs_k < K)[:, None] & (offs_n < N)[None, :], other=0.0)
        acc = tl.dot(xa, wb, acc)
        x_ptr += BK
        w_ptr += BK

    bias = tl.load(b_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    acc += bias[None, :]

    ymask = (offs_m < M)[:, None] & (offs_n < N)[None, :]
    tl.store(y_ptr + rm * N + rn, acc.to(y_ptr.dtype.element_ty), mask=ymask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.hardtanh = nn.Hardtanh(min_val=0.0, max_val=1.0)
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        weight = self.linear.weight
        bias = self.linear.bias
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 64
        BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _hardtanh_linear_gemm[grid](x, weight, bias, y, M, N, K, BM=BM, BN=BN, BK=BK)
        return y
