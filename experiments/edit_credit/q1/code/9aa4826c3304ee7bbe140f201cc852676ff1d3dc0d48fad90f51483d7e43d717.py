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

    a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]   # (BM, BK)
    b_ptrs = W + offs_n[None, :] * K + offs_k[:, None]   # (BK, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        if EVEN_K:
            a = tl.load(a_ptrs)                          # (BM, BK)
            b = tl.load(b_ptrs)                          # (BK, BN)
        else:
            a = tl.load(a_ptrs, mask=(offs_k[None, :] < K), other=0.0)
            b = tl.load(b_ptrs, mask=(offs_k[:, None] < K), other=0.0)
        prod = a * b                                     # (BM, BN) 2D broadcast
        for kk in range(BK):
            acc += prod[:, kk]                           # reduce over k
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(B + offs_n)                           # (BN,)
    acc += bias[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    if EVEN_M and EVEN_N:
        tl.store(c_ptrs, acc)
    else:
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, acc, mask=mask)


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
        h = _linear(x, self.weight1, self.bias1, 16, 16, 128)
        # layer2: h @ weight2.T + bias2  -> (M, output)
        y = _linear(h, self.weight2, self.bias2, 16, 16, 256)
        return y
