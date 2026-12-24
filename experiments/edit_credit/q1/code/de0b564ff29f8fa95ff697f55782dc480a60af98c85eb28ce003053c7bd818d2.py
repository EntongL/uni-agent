import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator: x -> Hardtanh(min_val=0, max_val=1) -> Linear(in_features, out_features).
# y = clamp(x, 0, 1) @ W^T + b, with x [M, K], W row-major [N, K], b [N], y [M, N].
#
# _hardtanh_gemm: one fused Triton GEMM. The hardtanh clamp is applied to the loaded x
# tile, then a single dot produces the [M, N] product. Every load and store is
# bounds-masked against (M, N, K).
# _add_bias: adds the learned Linear bias b (shape [N]) to each output row.
@triton.jit
def _hardtanh_gemm(
    x_ptr, w_ptr, y_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    rm = offs_m[:, None]
    rn = offs_n[None, :]
    rk = offs_k[None, :]

    xm = (offs_m < M)[:, None] & (offs_k < K)[None, :]
    wm = (offs_k < K)[:, None] & (offs_n < N)[None, :]

    x_tile = tl.load(x_ptr + rm * K + rk, mask=xm, other=0.0)
    x_tile = tl.minimum(tl.maximum(x_tile, 0.0), 1.0)
    w_tile = tl.load(w_ptr + rk * K + rn, mask=wm, other=0.0)

    acc = tl.dot(x_tile, w_tile)
    tl.store(y_ptr + rm * N + rn, acc.to(y_ptr.dtype.element_ty),
             mask=(offs_m < M)[:, None] & (offs_n < N)[None, :])


@triton.jit
def _add_bias(y_ptr, b_ptr, M, N, BN: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BN)
    yn = (offs_n < N)
    ptr = y_ptr + row * N + offs_n
    val = tl.load(ptr, mask=yn, other=0.0).to(tl.float32)
    bias = tl.load(b_ptr + offs_n, mask=yn, other=0.0).to(tl.float32)
    tl.store(ptr, (val + bias).to(y_ptr.dtype.element_ty), mask=yn)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        weight = self.linear.weight
        bias = self.linear.bias
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 64
        BN = 64
        BK = 1024
        _hardtanh_gemm[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, weight, y, M, N, K, BM=BM, BN=BN, BK=BK)

        BNB = triton.next_power_of_2(N)
        _add_bias[(M,)](y, bias, M, N, BN=BNB)
        return y
