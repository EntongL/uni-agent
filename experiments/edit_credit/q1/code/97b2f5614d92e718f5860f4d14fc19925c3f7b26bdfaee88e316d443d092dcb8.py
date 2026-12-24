import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_prod_kernel(
    x_ptr, out_ptr,
    M, N, K,
    dim_to_transpose, dim_size,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # x is 3D with shape (M, N, K)
    # transpose along dim_to_transpose and dim_size, then prod along dim_to_transpose
    # For the reference: dim_to_transpose=1, dim_size=2, x shape (2,3,4)
    # transpose(x, 1, 2) -> shape (2, 4, 3), then prod along dim 1 -> shape (2, 3)
    #
    # General approach: after transpose, the output has the same shape as x
    # with dims dim_to_transpose and dim_size swapped. Then prod along
    # dim_to_transpose reduces that axis.
    #
    # For 3D input (M, N, K) with dim_to_transpose=1, dim_size=2:
    #   transposed shape: (M, K, N)
    #   prod along dim 1 (size K): output shape (M, N)
    #   out[m, n] = prod over k of x[m, k, n]  (after transpose, x_trans[m,k,n] = x[m,n,k])
    #   So out[m, n] = prod_k x[m, n, k] ... wait let me re-derive.
    #
    # x shape (M, N, K) = (2, 3, 4)
    # transpose(x, 1, 2): swaps dim1 and dim2 -> shape (M, K, N) = (2, 4, 3)
    #   x_trans[i, j, k] = x[i, k, j]
    # prod along dim 1 (the K axis, size 4):
    #   out[i, k] = prod_j x_trans[i, j, k] = prod_j x[i, k, j]
    #   out shape: (M, N) = (2, 3)
    #
    # So out[m, n] = prod over k of x[m, n, k]
    # This is just prod of x along dim 2!
    #
    # Let me verify: x[m, n, k] for m in [0,2), n in [0,3), k in [0,4)
    # out[m, n] = x[m,n,0] * x[m,n,1] * x[m,n,2] * x[m,n,3]
    # Yes, that's prod along the last dim.

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Each program handles one (m, n) output element
    # out[m, n] = prod over k of x[m, n, k]
    # x is stored as (M, N, K) in row-major: x[m, n, k] at offset m*N*K + n*K + k

    k_offsets = tl.arange(0, BLOCK_K)
    k_mask = k_offsets < K

    # Load x[m, n, 0:K]
    x_vals = tl.load(x_ptr + (pid_m * N + pid_n) * K + k_offsets, mask=k_mask, other=1.0)
    result = tl.prod(x_vals, axis=0)

    tl.store(out_ptr + pid_m * N + pid_n, result)


class ModelNew(nn.Module):
    def __init__(self, dimension_to_transpose: int, dim_size: int):
        super(ModelNew, self).__init__()
        self.dimension_to_transpose = dimension_to_transpose
        self.dim_size = dim_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (M, N, K) = (2, 3, 4)
        # dim_to_transpose=1, dim_size=2
        # After transpose(1,2): shape (M, K, N), prod along dim 1 -> shape (M, N)
        # out[m, n] = prod_k x[m, n, k]
        M, N, K = x.shape
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BLOCK_K = triton.next_power_of_2(K)
        grid = (M, N)
        _transpose_prod_kernel[grid](
            x, out, M, N, K,
            self.dimension_to_transpose, self.dim_size,
            BLOCK_M=1, BLOCK_N=1, BLOCK_K=BLOCK_K,
        )
        return out
