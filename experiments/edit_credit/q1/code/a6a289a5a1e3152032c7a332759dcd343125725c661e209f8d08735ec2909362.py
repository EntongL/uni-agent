import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Fused: out[b] = mean_n selu( x[b,:] @ W^T + b[n] )
#   x: (B, K)  W: (N, K)  b: (N,)  out: (B,)
# GEMM via tl.dot (no 3D elementwise broadcast), SELU + mean fused in Triton.
# Inputs are cast to fp32 and the accumulator is fp32: bf16/fp16 MMA accumulators
# on NPU lose too much precision for this cancellation-heavy mean-of-256-SLEU, so
# fp32 dot (exact at these sizes) matches the reference.
# SELU(x) = x                        if x >= 0
#         = scale*(alpha*exp(x)-alpha) if x < 0
@triton.jit
def _selu_linear_mean_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < B

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        # x: (BLOCK_M, BLOCK_K)  rows = x[m, k]
        x_ptrs = x_ptr + offs_m[:, None] * K + (k0 + offs_k)[None, :]
        # w: (BLOCK_N, BLOCK_K)  rows = w[n, k]  (K-contiguous, no transpose load)
        w_ptrs = w_ptr + offs_n[:, None] * K + (k0 + offs_k)[None, :]
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        w = tl.load(w_ptrs).to(tl.float32)
        # out[m, n] = sum_k x[m, k] * w[n, k]
        acc = tl.dot(x, tl.trans(w), acc)

    b = tl.load(b_ptr + offs_n).to(tl.float32)
    acc += b[None, :]

    alpha = 1.6732632423543772848170429916717
    scale = 1.0507009873554804934193349852946
    neg = scale * (alpha * tl.exp(acc) - alpha)
    y = tl.where(acc >= 0, acc, neg)

    out = tl.sum(y, axis=1) / N
    tl.store(out_ptr + offs_m, out, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        B, K = x.shape
        N = self.out_features
        x = x.contiguous()
        W = self.linear.weight
        Bv = self.linear.bias
        out = torch.empty(B, device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 32
        grid = (triton.cdiv(B, BLOCK_M),)
        _selu_linear_mean_kernel[grid](
            x, W, Bv, out,
            B, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
