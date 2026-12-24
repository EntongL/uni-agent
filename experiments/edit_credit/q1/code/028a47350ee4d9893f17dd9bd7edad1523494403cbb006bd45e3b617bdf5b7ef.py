import torch
import triton
import triton.language as tl


@triton.jit
def _fused_count_nonzero_mul_dim0(X_ptr, Res_ptr,
                                   M, N,
                                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Fused kernel: for dim=0, each program handles BLOCK_N columns.
    Loads full tile (M x BLOCK_N), computes count per column, then multiplies."""
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x_vals = tl.load(x_ptrs, mask=mask_2d, other=0.0)

    # count nonzeros along dim=0 (axis 0 of the tile)
    nonzero = (x_vals != 0).to(tl.int32)
    counts = tl.sum(nonzero, axis=0)  # shape (BLOCK_N,)

    # multiply: result[i,j] = count[j] * x[i,j]
    res = x_vals * counts[None, :].to(x_vals.dtype)

    res_ptrs = Res_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(res_ptrs, res, mask=mask_2d)


@triton.jit
def _fused_count_nonzero_mul_dim1(X_ptr, Res_ptr,
                                   M, N,
                                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Fused kernel: for dim=1, each program handles BLOCK_M rows.
    Loads full tile (BLOCK_M x N), computes count per row, then multiplies."""
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x_vals = tl.load(x_ptrs, mask=mask_2d, other=0.0)

    # count nonzeros along dim=1 (axis 1 of the tile)
    nonzero = (x_vals != 0).to(tl.int32)
    counts = tl.sum(nonzero, axis=1)  # shape (BLOCK_M,)

    # multiply: result[i,j] = count[i] * x[i,j]
    res = x_vals * counts[:, None].to(x_vals.dtype)

    res_ptrs = Res_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(res_ptrs, res, mask=mask_2d)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        M, N = x.shape[0], x.shape[1]
        dim = self.input_shape
        res = torch.empty_like(x)

        if dim == 0:
            BN = triton.next_power_of_2(N)
            BM = triton.next_power_of_2(M)
            grid = (triton.cdiv(N, BN),)
            _fused_count_nonzero_mul_dim0[grid](x, res, M, N, BLOCK_M=BM, BLOCK_N=BN)
        else:
            BM = triton.next_power_of_2(M)
            BN = triton.next_power_of_2(N)
            grid = (triton.cdiv(M, BM),)
            _fused_count_nonzero_mul_dim1[grid](x, res, M, N, BLOCK_M=BM, BLOCK_N=BN)

        return res
