import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# out = expm1( silu( x @ W^T + b ) )
# x:(M,K)  W:(N,K)  b:(N,)  out:(M,N)
# GEMM forced to fp32 accumulation (no fp16/tf32 fast path); epilogue fused.
@triton.jit
def _linear_silu_expm1_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs).to(tl.float32)
        bmat = tl.load(w_ptrs).to(tl.float32)
        acc = tl.dot(a, bmat, acc, out_dtype=tl.float32)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(b_ptr + offs_n)
    z = acc + bias[None, :]

    # silu(z) = z / (1 + exp(-z))
    s = z / (1.0 + tl.exp(-z))
    # expm1(s) = exp(s) - 1  (fp32 exp, accurate across the silu range)
    out = tl.exp(s) - 1.0

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.weight = nn.Parameter(torch.empty(in_features, in_features, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(in_features, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1.0 / math.sqrt(in_features)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.in_features
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_silu_expm1_kernel[grid](
            x, self.weight, self.bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
