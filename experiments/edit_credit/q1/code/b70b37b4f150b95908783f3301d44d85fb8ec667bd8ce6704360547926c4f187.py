import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_clip_linear_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    M, N, K,
    clip_min, clip_max,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused SiLU + clip + Linear (GEMM) kernel.
    X: (M, K) input
    W: (N, K) weight (nn.Linear stores weight as (out_features, in_features))
    B: (N,) bias
    OUT: (M, N) output
    OUT[m, n] = sum_k (silu_clip(X[m,k]) * W[n,k]) + B[n]
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Masks
    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        rk = k_start + tl.arange(0, BLOCK_K)
        mask_k = rk < K

        # Load X tile: (BLOCK_M, BLOCK_K)
        x_ptrs = X_ptr + rm[:, None] * K + rk[None, :]
        x_mask = mask_m[:, None] & mask_k[None, :]
        x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)

        # Apply SiLU: x * sigmoid(x) = x / (1 + exp(-x))
        silu_x = x_tile / (1.0 + tl.exp(-x_tile))

        # Clip
        silu_x = tl.maximum(silu_x, clip_min)
        silu_x = tl.minimum(silu_x, clip_max)

        # Load W tile: (BLOCK_N, BLOCK_K)
        # W is (N, K), we need W[n, k] for each n, k
        w_ptrs = W_ptr + rn[None, :] * K + rk[:, None]
        w_mask = mask_n[None, :] & mask_k[:, None]
        w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)  # (BLOCK_K, BLOCK_N)

        # acc += silu_x @ w_tile  -> (BLOCK_M, BLOCK_K) @ (BLOCK_K, BLOCK_N) = (BLOCK_M, BLOCK_N)
        acc = tl.dot(silu_x, w_tile, acc)

    # Add bias
    bias_ptrs = B_ptr + rn
    bias_mask = mask_n
    bias = tl.load(bias_ptrs, mask=bias_mask, other=0.0)  # (BLOCK_N,)
    acc += bias[None, :]

    # Store output
    out_ptrs = OUT_ptr + rm[:, None] * N + rn[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, clip_min, clip_max):
        super().__init__()
        self.input_features = input_features
        self.output_features = output_features
        self.clip_min = clip_min
        self.clip_max = clip_max
        # Initialize weight and bias same as nn.Linear
        self.weight = nn.Parameter(torch.empty(output_features, input_features))
        self.bias = nn.Parameter(torch.empty(output_features))
        # Initialize like nn.Linear does
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        bound = 1 / (input_features ** 0.5)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        M, K = x.shape
        N = self.output_features
        x_contig = x.contiguous()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 64)
        BLOCK_N = min(triton.next_power_of_2(N), 64)
        BLOCK_K = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_clip_linear_kernel[grid](
            x_contig, self.weight, self.bias, out,
            M, N, K,
            self.clip_min, self.clip_max,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
