import torch
import triton
import triton.language as tl


@triton.jit
def _fused_linear_cat_add_kernel(
    X_ptr, W1_ptr, B1_ptr, W2_ptr, B2_ptr, Out_ptr,
    M, N1, N2, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    N_total = N1 + N2

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N_total

    # Precompute column masks outside the loop
    n1_mask = offs_n < N1  # [BLOCK_N]
    n2_idx = offs_n - N1
    n2_mask = (offs_n >= N1) & (offs_n < N_total)  # [BLOCK_N]

    # Safe row indices
    w1_row = tl.where(n1_mask, offs_n, 0)  # [BLOCK_N]
    w2_row = tl.where(n2_mask, n2_idx, 0)  # [BLOCK_N]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K

        # Load X tile: [BLOCK_M, BLOCK_K]
        x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
        x_mask = mask_m[:, None] & mask_k[None, :]
        x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)

        # Load W1 tile: [BLOCK_N, BLOCK_K] (only valid where n1_mask)
        w1_ptrs = W1_ptr + w1_row[:, None] * K + offs_k[None, :]
        w1_mask = n1_mask[:, None] & mask_k[None, :]
        w1_tile = tl.load(w1_ptrs, mask=w1_mask, other=0.0)

        # Load W2 tile: [BLOCK_N, BLOCK_K] (only valid where n2_mask)
        w2_ptrs = W2_ptr + w2_row[:, None] * K + offs_k[None, :]
        w2_mask = n2_mask[:, None] & mask_k[None, :]
        w2_tile = tl.load(w2_ptrs, mask=w2_mask, other=0.0)

        # Select per-column
        w_tile = tl.where(n1_mask[:, None], w1_tile, w2_tile)  # [BLOCK_N, BLOCK_K]

        # acc += x_tile @ w_tile^T
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # Load biases (outside loop now, masks are defined)
    b1_val = tl.load(B1_ptr + w1_row, mask=n1_mask, other=0.0)
    b2_val = tl.load(B2_ptr + w2_row, mask=n2_mask, other=0.0)
    bias = tl.where(n1_mask, b1_val, b2_val)  # [BLOCK_N]

    acc += bias[None, :]

    # cat then add(x,x) = 2*x
    acc = 2.0 * acc

    out_ptrs = Out_ptr + offs_m[:, None] * N_total + offs_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, output_dim1, output_dim2, dim):
        super().__init__()
        self.linear1 = torch.nn.Linear(input_dim, output_dim1)
        self.linear2 = torch.nn.Linear(input_dim, output_dim2)
        self.dim = dim
        self.input_dim = input_dim
        self.output_dim1 = output_dim1
        self.output_dim2 = output_dim2

    def forward(self, x):
        M, K = x.shape
        N1 = self.output_dim1
        N2 = self.output_dim2
        N_total = N1 + N2

        W1 = self.linear1.weight  # [N1, K]
        b1 = self.linear1.bias    # [N1]
        W2 = self.linear2.weight  # [N2, K]
        b2 = self.linear2.bias    # [N2]

        out = torch.empty((M, N_total), device=x.device, dtype=x.dtype)

        # Choose block sizes - must be >= 16 for tl.dot
        BLOCK_M = max(triton.next_power_of_2(M), 16)
        BLOCK_N = max(triton.next_power_of_2(N_total), 16)
        BLOCK_K = max(triton.next_power_of_2(K), 16)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N_total, BLOCK_N))

        _fused_linear_cat_add_kernel[grid](
            x, W1, b1, W2, b2, out,
            M, N1, N2, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        return out
