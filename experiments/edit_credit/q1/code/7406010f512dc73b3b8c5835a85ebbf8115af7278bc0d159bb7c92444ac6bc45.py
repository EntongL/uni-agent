import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    X,          # pointer to (M, K)  input  (fp32)
    W,          # pointer to (N, K)  weight (row n, col k) (fp32)
    B,          # pointer to (N,)    bias   (fp32)
    C,          # pointer to (M, N)  output (fp32)
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    # fp64 accumulation so fp64-rounding-of-fp32-ops matches cuBLAS fp32 to ~1e-15
    acc = tl.zeros((BM, BN), dtype=tl.float64)
    for _ in range(0, tl.cdiv(K, BK)):
        if EVEN_K:
            a = tl.load(x_ptrs).to(tl.float64)
            b = tl.load(w_ptrs).to(tl.float64)
        else:
            a = tl.load(x_ptrs, mask=(offs_k[None, :] < K), other=0.0).to(tl.float64)
            b = tl.load(w_ptrs, mask=(offs_k[:, None] < K), other=0.0).to(tl.float64)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK

    bias_ptrs = B + offs_n
    if EVEN_N:
        bias = tl.load(bias_ptrs).to(tl.float64)
    else:
        bias = tl.load(bias_ptrs, mask=offs_n < N, other=0.0).to(tl.float64)
    acc += bias[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    out = acc.to(tl.float32)
    if EVEN_M and EVEN_N:
        tl.store(c_ptrs, out)
    else:
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, out, mask=mask)


def _linear(x, weight, bias, BM, BN, BK):
    M, K = x.shape
    N = weight.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    EVEN_M = (M % BM) == 0
    EVEN_N = (N % BN) == 0
    EVEN_K = (K % BK) == 0
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _linear_kernel[grid](
        x, weight, bias, out, M, N, K,
        BM=BM, BN=BN, BK=BK,
        EVEN_M=EVEN_M, EVEN_N=EVEN_N, EVEN_K=EVEN_K,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        # layer1: x @ weight1.T + bias1  -> (M, hidden)
        h = _linear(x, self.weight1, self.bias1, 64, 64, 64)
        # layer2: h @ weight2.T + bias2  -> (M, output)
        y = _linear(h, self.weight2, self.bias2, 64, 64, 64)
        return y
