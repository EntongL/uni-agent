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
    # Each program computes a BLOCK_M x BLOCK_N tile of the output
    # Output shape: (M, N) where N = output_features
    # Weight shape: (2*N, K), we need W[:N, :] and W[N:, :]
    # X shape: (M, K)

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # X pointer: (M, K) row-major
    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W is (2*N, K) row-major, W[i, k] at W_ptr + i*K + k
    # We need dot(X[m,:], W[n,:]) for n in [0,N) and n in [N, 2N)
    # W1_tile[k, n] = W[n, k] -> W_ptr + n*K + k
    w1_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]  # (BLOCK_K, BLOCK_N)
    w2_ptrs = W_ptr + (offs_n[None, :] + N) * K + offs_k[:, None]  # (BLOCK_K, BLOCK_N)

    b1_ptrs = B_ptr + offs_n
    b2_ptrs = B_ptr + offs_n + N

    acc1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)
    acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)

    mask_m = offs_m < M
    mask_n = offs_n < N

    for k_start in range(0, K, BLOCK_K):
        current_k = k_start + offs_k
        mask_k = current_k < K
        x_mask = mask_m[:, None] & mask_k[None, :]
        w_mask = mask_k[:, None] & mask_n[None, :]

        x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)
        w1_tile = tl.load(w1_ptrs, mask=w_mask, other=0.0)
        w2_tile = tl.load(w2_ptrs, mask=w_mask, other=0.0)

        acc1 = tl.dot(x_tile, w1_tile, acc1)
        acc2 = tl.dot(x_tile, w2_tile, acc2)

        x_ptrs += BLOCK_K
        w1_ptrs += BLOCK_K
        w2_ptrs += BLOCK_K

    # Load biases
    b_mask = mask_n
    b1 = tl.load(b1_ptrs, mask=b_mask, other=0.0)
    b2 = tl.load(b2_ptrs, mask=b_mask, other=0.0)

    acc1 += b1[None, :]
    acc2 += b2[None, :]

    # GLU: out = acc1 * sigmoid(acc2)
    sigmoid_acc2 = tl.sigmoid(acc2)
    out = acc1 * sigmoid_acc2

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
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

        BLOCK_M = 128
        BLOCK_N = 64
        BLOCK_K = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        _fused_matmul_glu_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )

        return out
