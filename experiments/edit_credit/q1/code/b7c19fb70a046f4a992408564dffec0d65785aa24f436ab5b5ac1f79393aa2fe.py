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
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    i = tl.arange(0, BM)
    j = tl.arange(0, BN)
    offs_m = pid_m * BM + i
    offs_n = pid_n * BN + j

    x_base = X + offs_m * K
    w_base = W + offs_n * K

    # Accumulate the reduction over K in fp64.  The per-element product is
    # computed in fp32 (identical rounding to torch's fp32 GEMM) and only the
    # summation is done in fp64, so the result matches the reference far more
    # tightly than an fp32 matmul whose accumulation order differs from
    # torch's optimized GEMM.  Uses elementwise outer-product + reduction
    # (no tensor indexing, no tl.dot).
    acc = tl.zeros((BN,), dtype=tl.float64)
    for k in range(0, K):
        xk = tl.load(x_base + k)                 # (BM,) fp32
        wk = tl.load(w_base + k)                 # (BN,) fp32
        prod = xk[:, None] * wk[None, :]         # (BM, BN) fp32 outer product
        acc += tl.sum(prod.to(tl.float64), axis=0)   # reduce over M -> (BN,) fp64

    bias = tl.load(B + offs_n)                   # (BN,) fp32
    acc += bias.to(tl.float64)                   # (BN,) fp64

    out = acc.to(tl.float32)                     # (BN,) fp32
    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    if EVEN_M and EVEN_N:
        tl.store(c_ptrs, out[None, :])
    else:
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, out[None, :], mask=mask)


def _linear(x, weight, bias, BM, BN):
    M, K = x.shape
    N = weight.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    EVEN_M = (M % BM) == 0
    EVEN_N = (N % BN) == 0
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _linear_kernel[grid](
        x, weight, bias, out, M, N, K,
        BM=BM, BN=BN,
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
        h = _linear(x, self.weight1, self.bias1, 16, 16)
        # layer2: h @ weight2.T + bias2  -> (M, output)
        y = _linear(h, self.weight2, self.bias2, 16, 16)
        return y
