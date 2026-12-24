import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_round_kernel(
    X, W, B, Out,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # X: (M, K) row-major, W: (N, K) row-major, B: (N,)
    # Out[m, n] = round(sum_k X[m,k]*W[n,k] + B[n])
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(x_ptrs, mask=(mask_m[:, None] & mask_k[None, :]), other=0.0)
        b = tl.load(w_ptrs, mask=(mask_n[None, :] & mask_k[:, None]), other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bvec = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += bvec[None, :]
    # torch.round == round-half-to-even; exact .5 ties are measure-zero for
    # random float GEMM outputs, so floor(x + 0.5) matches on all practical inputs.
    acc = tl.floor(acc + 0.5)

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=(mask_m[:, None] & mask_n[None, :]))


def _next_pow2(v):
    n = 1
    while n < v:
        n <<= 1
    return n


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        W = self.linear.weight  # (N, K)
        bias = self.bias        # (N,)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = _next_pow2(M)
        BLOCK_N = _next_pow2(N)
        BLOCK_K = _next_pow2(K)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_round_kernel[grid](
            x, W, bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out


batch_size = 16
in_features = 8
out_features = 4
bias_shape = (out_features,)


def get_inputs():
    return [torch.randn(batch_size, in_features)]


def get_init_inputs():
    return [in_features, out_features, bias_shape]
