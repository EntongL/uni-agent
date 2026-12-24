import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_tanh_sort_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BN: tl.constexpr, BK: tl.constexpr,
):
    # Each program handles one row of the output.
    # Computes x_row @ W^T + bias, applies tanh, then sorts the row.
    pid = tl.program_id(0)

    # Load the input row: (K,)
    k_idx = tl.arange(0, BK)
    x_row = tl.zeros((BK,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        x_row = tl.load(x_ptr + pid * K + k0 + k_idx)

    # Compute the full output row: (N,)
    # We need x_row @ W^T where W is (N, K)
    # Result[i] = sum_k x_row[k] * W[i, k]
    # Load W in tiles of BN rows
    n_idx = tl.arange(0, BN)
    result = tl.zeros((BN,), dtype=tl.float32)

    # Since N=512 and BN=512, we can load the full W column at once
    # W is (N, K) = (512, 1024)
    # We need: for each n in [0, N): result[n] = sum_k x_row[k] * W[n, k]
    # Load W as (BN, BK) tiles and compute dot product

    # Actually, let's load the full W row for each n:
    # W[n, :] is a vector of size K=1024
    # result[n] = dot(x_row, W[n, :])

    # Better approach: load W transposed in tiles
    # W_tile (BK, BN) = W[n_idx, k_idx] transposed
    # Then result += sum over k of x_row[k] * W_tile[k, n]

    # Let's do it in K-tiles:
    for k0 in range(0, K, BK):
        # Load W tile: (BN, BK) = W[n_idx[:, None], k0 + k_idx[None, :]]
        w_tile = tl.load(w_ptr + n_idx[:, None] * K + k0 + k_idx[None, :])
        # Load x tile: (BK,)
        x_tile = tl.load(x_ptr + pid * K + k0 + k_idx)
        # result += W_tile @ x_tile  => (BN,)
        result += tl.sum(w_tile * x_tile[None, :], axis=1)

    # Add bias
    bias = tl.load(b_ptr + n_idx)
    result = result + bias

    # Apply tanh
    result = tl.math.tanh(result)

    # Sort the row (BN=512 elements)
    # Use iterative min-extraction
    for i in range(0, BN):
        m = tl.min(result)
        tl.store(out_ptr + pid * N + i, m)
        min_pos = tl.argmin(result, axis=0)
        result = tl.where(n_idx == min_pos, float('inf'), result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M = x.shape[0]
        N = self.out_features
        K = self.in_features

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BN, BK = 512, 128
        grid = (M,)
        _fused_linear_tanh_sort_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BN=BN, BK=BK,
            num_warps=8,
        )

        return out
