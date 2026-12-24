import torch
import triton
import triton.language as tl


@triton.jit
def _fused_matmul_glu_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Fused matmul + bias + GLU kernel
    # X: (M, K), W: (2*N, K), B: (2*N,), OUT: (M, N)
    # OUT[m, n] = (X @ W1^T + B1)[m,n] * sigmoid((X @ W2^T + B2)[m,n])
    # where W1 = W[:N], W2 = W[N:]

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # Load X tile: (BLOCK_M, BLOCK_K)
    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    x_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
    x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)

    # Load W1^T tile: (BLOCK_K, BLOCK_N) - W1[n, k] is at W_ptr + n*K + k
    w1_ptrs = W_ptr + offs_k[:, None] + offs_n[None, :] * K
    w1_mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)
    w1_tile = tl.load(w1_ptrs, mask=w1_mask, other=0.0)

    # Load W2^T tile: (BLOCK_K, BLOCK_N) - W2[n, k] is at W_ptr + (N+n)*K + k
    w2_ptrs = W_ptr + offs_k[:, None] + (offs_n[None, :] + N) * K
    w2_mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)
    w2_tile = tl.load(w2_ptrs, mask=w2_mask, other=0.0)

    # Matrix multiply
    acc1 = tl.dot(x_tile, w1_tile)
    acc2 = tl.dot(x_tile, w2_tile)

    # Load biases
    b1 = tl.load(B_ptr + offs_n, mask=offs_n < N, other=0.0)
    b2 = tl.load(B_ptr + offs_n + N, mask=offs_n < N, other=0.0)

    acc1 += b1[None, :]
    acc2 += b2[None, :]

    # GLU: out = acc1 * sigmoid(acc2)
    out = acc1 * tl.sigmoid(acc2)

    # Store output
    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, out, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_features, output_features):
        super().__init__()
        self.linear = torch.nn.Linear(input_features, 2 * output_features)
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, x):
        M, K = x.shape
        N = self.output_features
        weight = self.linear.weight
        bias = self.linear.bias

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        # Use full K dimension in one block since K=128
        BLOCK_M = 128
        BLOCK_N = 64
        BLOCK_K = 128

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        _fused_matmul_glu_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )

        return out
