import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_matmul_glu_kernel(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Each program computes a BLOCK_M x BLOCK_N tile of the output
    # N here is output_features (half of 2*output_features)
    # We need to compute both halves: cols [pid_n*BN : (pid_n+1)*BN] and [N + pid_n*BN : N + (pid_n+1)*BN]

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # X is (M, K), W is (2*N, K) so W.t() is (K, 2*N)
    # We need X @ W.t() for columns [0:N] and [N:2*N]
    # W row index for first half: offs_n, for second half: N + offs_n

    x_mask_m = offs_m < M
    n_mask = offs_n < N

    # Load X tile: (BLOCK_M, BLOCK_K)
    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    x_mask = x_mask_m[:, None] & (offs_k[None, :] < K)

    acc_first = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)
    acc_second = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        k_mask = (k_start + offs_k) < K
        x_tile = tl.load(x_ptrs, mask=x_mask_m[:, None] & k_mask[None, :], other=0.0)

        # W first half: row = offs_n, col = k_start + offs_k
        w1_ptrs = W_ptr + offs_n[None, :] * K + (k_start + offs_k)[:, None]
        w1_mask = k_mask[:, None] & n_mask[None, :]
        w1_tile = tl.load(w1_ptrs, mask=w1_mask, other=0.0)

        # W second half: row = N + offs_n, col = k_start + offs_k
        w2_ptrs = W_ptr + (N + offs_n)[None, :] * K + (k_start + offs_k)[:, None]
        w2_tile = tl.load(w2_ptrs, mask=w1_mask, other=0.0)

        acc_first = tl.dot(x_tile, tl.trans(w1_tile), acc_first)
        acc_second = tl.dot(x_tile, tl.trans(w2_tile), acc_second)

        x_ptrs += BLOCK_K

    # Add bias
    b1_ptrs = B_ptr + offs_n
    b2_ptrs = B_ptr + N + offs_n
    b1 = tl.load(b1_ptrs, mask=n_mask, other=0.0)
    b2 = tl.load(b2_ptrs, mask=n_mask, other=0.0)

    acc_first += b1[None, :]
    acc_second += b2[None, :]

    # GLU: first * sigmoid(second)
    result = acc_first * tl.sigmoid(acc_second)

    # Store output: (M, N)
    out_ptrs = Out_ptr + offs_m[:, None] * N + offs_n[None, :]
    out_mask = x_mask_m[:, None] & n_mask[None, :]
    tl.store(out_ptrs, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features):
        super().__init__()
        self.linear = nn.Linear(input_features, 2 * output_features)
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, x):
        M, K = x.shape
        N = self.output_features
        weight = self.linear.weight  # (2*N, K)
        bias = self.linear.bias      # (2*N,)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 128)
        BLOCK_N = min(triton.next_power_of_2(N), 128)
        BLOCK_K = min(triton.next_power_of_2(K), 128)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_matmul_glu_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
