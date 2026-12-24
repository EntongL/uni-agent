import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_silu_clip_linear_kernel(X, W, B, C,
                                   M, N, K,
                                   clip_min, clip_max,
                                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """
    Fused kernel: C[m,n] = sum_k clip(silu(X[m,k])) * W[n,k] + B[n]
    X: (M, K), W: (N, K), B: (N,), C: (M, N)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        rk = k_start + tl.arange(0, BLOCK_K)
        # Load X tile: (BLOCK_M, BLOCK_K)
        x_ptrs = X + rm[:, None] * K + rk[None, :]
        x_mask = (rm[:, None] < M) & (rk[None, :] < K)
        x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)

        # Apply SiLU: x * sigmoid(x) = x / (1 + exp(-x))
        sigmoid_x = 1.0 / (1.0 + tl.exp(-x_tile))
        silu_x = x_tile * sigmoid_x

        # Apply clip
        silu_x = tl.maximum(silu_x, clip_min)
        silu_x = tl.minimum(silu_x, clip_max)

        # Load W tile: (BLOCK_N, BLOCK_K)
        w_ptrs = W + rn[:, None] * K + rk[None, :]
        w_mask = (rn[:, None] < N) & (rk[None, :] < K)
        w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)

        # Accumulate: acc += silu_x @ w_tile^T
        acc = tl.dot(silu_x, tl.trans(w_tile), acc)

    # Add bias
    bias_ptrs = B + rn
    bias_mask = rn < N
    bias_val = tl.load(bias_ptrs, mask=bias_mask, other=0.0)
    acc = acc + bias_val[None, :]

    # Store C
    c_ptrs = C + rm[:, None] * N + rn[None, :]
    c_mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, clip_min, clip_max):
        super().__init__()
        self.clip_min = float(clip_min)
        self.clip_max = float(clip_max)
        # Match reference structure: use nn.Linear for weight/bias params
        self.silu = nn.SiLU()
        self.linear = nn.Linear(input_features, output_features)

    def forward(self, x):
        M, K = x.shape
        N = self.linear.out_features
        device = x.device
        dtype = x.dtype

        # Get weight (N, K) and bias (N,) from linear layer
        w = self.linear.weight  # (N, K)
        b = self.linear.bias    # (N,)

        output = torch.empty(M, N, device=device, dtype=dtype)

        # Choose block sizes
        BLOCK_M = 64 if M <= 64 else 128
        BLOCK_N = 64 if N <= 64 else 128
        BLOCK_K = 32

        # Ensure power of 2 for tl.dot
        BLOCK_M = max(triton.next_power_of_2(M), 16)
        BLOCK_N = max(triton.next_power_of_2(N), 16)
        if BLOCK_M > 128:
            BLOCK_M = 128
        if BLOCK_N > 128:
            BLOCK_N = 128

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_silu_clip_linear_kernel[grid](x, w, b, output,
                                             M, N, K,
                                             self.clip_min, self.clip_max,
                                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

        return output
