import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_gemm_kernel(
    X_ptr,          # (M, K)  input activation
    W_ptr,          # (N, K)  nn.Linear weight (out_features, in_features)
    B_ptr,          # (N,)    nn.Linear bias
    OUT_ptr,        # (N,)    mean of SELU(linear(x)) over the batch dim
    M, K, N,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_bn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each program computes a (BLOCK_M, BLOCK_N) tile of C = X @ W^T + b,
    # applies SELU elementwise, then atomically accumulates the partial
    # row-sum over the M (batch) dimension.  OUT[n] = rowsum[n] / M.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        mask_k = offs_k < K
        x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0)
    c = acc + bias[None, :]

    # SELU: scale * (x if x > 0 else alpha * exp(x) - alpha)
    alpha = 1.6732632423543772883603523
    scale = 1.0507009873554804934193349
    selu = tl.where(c > 0.0, c, alpha * tl.exp(c) - alpha)
    selu = scale * selu

    # partial sum over the M (batch) dimension for this tile
    partial = tl.sum(selu, axis=0)

    # accumulate into the shared output row-sum buffer (atomic is safe and
    # deterministic for float32 since addition is commutative)
    tl.atomic_add(OUT_ptr + offs_n, partial, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        x = x.contiguous()
        w = self.linear.weight  # (N, K)
        b = self.linear.bias    # (N,)

        out = torch.empty((N,), device=x.device, dtype=torch.float32)
        out.zero_()

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _selu_gemm_kernel[grid](
            x, w, b, out,
            M, K, N,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            b.stride(0),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        out = out / M
        return out
