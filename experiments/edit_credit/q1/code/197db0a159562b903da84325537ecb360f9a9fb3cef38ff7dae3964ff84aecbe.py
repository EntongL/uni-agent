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
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # (BM, BK) input tile
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # (BN, BK) weight tile
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    # Accumulate in fp64 via an explicit out_dtype so the per-product fp32
    # rounding (identical to torch's fp32 GEMM) is summed in double precision,
    # matching the reference far tighter than an fp32 matmul whose
    # accumulation order differs from torch's optimized GEMM.
    acc = tl.zeros((BM, BN), dtype=tl.float64)
    for _k in range(0, K, BK):
        if EVEN_M and EVEN_N:
            x_tile = tl.load(x_ptrs)                 # (BM, BK) fp32
            w_tile = tl.load(w_ptrs)                 # (BN, BK) fp32
        else:
            x_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
            w_mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)
            x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)
            w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float64)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n)                       # (BN,) fp32
    acc += bias[None, :].to(tl.float64)

    out = acc.to(tl.float32)                         # (BM, BN) fp32
    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    if EVEN_M and EVEN_N:
        tl.store(c_ptrs, out)
    else:
        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, out, mask=c_mask)


def _linear(x, weight, bias, BM, BN, BK):
    M, K = x.shape
    N = weight.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    EVEN_M = (M % BM) == 0
    EVEN_N = (N % BN) == 0
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _linear_kernel[grid](
        x, weight, bias, out, M, N, K,
        BM=BM, BN=BN, BK=BK,
        EVEN_M=EVEN_M, EVEN_N=EVEN_N,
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
        h = _linear(x, self.weight1, self.bias1, 16, 16, 16)
        # layer2: h @ weight2.T + bias2  -> (M, output)
        y = _linear(h, self.weight2, self.bias2, 16, 16, 16)
        return y
