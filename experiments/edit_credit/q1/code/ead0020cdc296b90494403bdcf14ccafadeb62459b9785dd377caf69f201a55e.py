import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_selu_kernel(
    X_ptr, W1_ptr, W2_ptr, Bias_ptr, Out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    Computes Out = SELU(X @ (W1+W2)^T + Bias)
    X: (M, K), W1: (N, K), W2: (N, K), Bias: (N,), Out: (M, N)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Compute tile offsets
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # Pointer bases
    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W1 and W2 are (N, K), we need W^T which is (K, N)
    # W1[n, k] is at W1_ptr + n * K + k
    # We want to load W1 tile as (BLOCK_K, BLOCK_N): W1[offs_n, offs_k] transposed
    w1_ptrs = W1_ptr + offs_n[None, :] * K + offs_k[:, None]  # (BLOCK_K, BLOCK_N)
    w2_ptrs = W2_ptr + offs_n[None, :] * K + offs_k[:, None]  # (BLOCK_K, BLOCK_N)

    # Masks
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    # Load X tile: (BLOCK_M, BLOCK_K)
    x_mask = mask_m[:, None] & mask_k[None, :]
    x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)

    # Load W tiles transposed: (BLOCK_K, BLOCK_N)
    w_mask = mask_k[:, None] & mask_n[None, :]
    w1_tile = tl.load(w1_ptrs, mask=w_mask, other=0.0)
    w2_tile = tl.load(w2_ptrs, mask=w_mask, other=0.0)

    # Combined W tile: (BLOCK_K, BLOCK_N)
    w_tile = w1_tile + w2_tile

    # Matrix multiply: (BLOCK_M, BLOCK_K) @ (BLOCK_K, BLOCK_N) = (BLOCK_M, BLOCK_N)
    acc = tl.dot(x_tile, w_tile)

    # Load bias: (BLOCK_N,)
    bias_ptrs = Bias_ptr + offs_n
    bias_mask = mask_n
    bias_tile = tl.load(bias_ptrs, mask=bias_mask, other=0.0)

    # Add bias
    acc = acc + bias_tile[None, :]

    # Apply SELU
    # For x > 0: SCALE * x
    # For x <= 0: ANEG * (exp(x) - 1)
    SCALE: tl.constexpr = 1.0507009873554805
    ANEG: tl.constexpr = 1.7580993408473757

    selu_pos = SCALE * acc
    selu_neg = ANEG * (tl.exp(acc) - 1.0)
    selu_out = tl.where(acc > 0, selu_pos, selu_neg)

    # Store output
    out_ptrs = Out_ptr + offs_m[:, None] * N + offs_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, selu_out, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.bmm = nn.Bilinear(in_features, in_features, out_features)
        self.selu = nn.SELU()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        # Get parameters from bilinear layer
        W1 = self.bmm.weight1  # (N, K)
        W2 = self.bmm.weight2  # (N, K)
        bias = self.bmm.bias    # (N,)

        # Ensure contiguous
        x_cont = x.contiguous()
        W1_cont = W1.contiguous()
        W2_cont = W2.contiguous()
        bias_cont = bias.contiguous()

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        # Choose block sizes
        BLOCK_M = min(triton.next_power_of_2(M), 64)
        BLOCK_N = min(triton.next_power_of_2(N), 64)
        BLOCK_K = triton.next_power_of_2(K)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        _bilinear_selu_kernel[grid](
            x_cont, W1_cont, W2_cont, bias_cont, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )

        return out
