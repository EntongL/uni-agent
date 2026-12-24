import torch
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_mul_kernel(
    x_ptr, out_ptr,
    M, N,
    dim,  # 0 or 1
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    if dim == 0:
        # count_nonzero along dim 0: result shape (N,)
        # Each program handles a tile of columns (pid_n * BLOCK_N range)
        # We need to sum over all M rows for each column
        # Strategy: each program handles BLOCK_N columns, loops over all M rows
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        count = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
        for m_start in range(0, M, BLOCK_M):
            offs_m = m_start + tl.arange(0, BLOCK_M)
            # Load tile: (BLOCK_M, BLOCK_N)
            x_tile = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :])
            # Count nonzeros: sum of (x != 0) along axis 0
            nonzero = (x_tile != 0).to(x_ptr.dtype.element_ty)
            col_sum = tl.sum(nonzero, axis=0)  # (BLOCK_N,)
            count += col_sum
        # Now count is (BLOCK_N,), broadcast multiply with x tile and store
        for m_start in range(0, M, BLOCK_M):
            offs_m = m_start + tl.arange(0, BLOCK_M)
            x_tile = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :])
            # broadcast count (BLOCK_N,) to (BLOCK_M, BLOCK_N)
            result = x_tile * count[None, :]
            tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result)
    else:
        # count_nonzero along dim 1: result shape (M,)
        # Each program handles BLOCK_M rows, loops over all N cols
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        count = tl.zeros((BLOCK_M,), dtype=x_ptr.dtype.element_ty)
        for n_start in range(0, N, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            x_tile = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :])
            nonzero = (x_tile != 0).to(x_ptr.dtype.element_ty)
            row_sum = tl.sum(nonzero, axis=1)  # (BLOCK_M,)
            count += row_sum
        for n_start in range(0, N, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            x_tile = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :])
            result = x_tile * count[:, None]
            tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        dim = self.input_shape
        out = torch.empty_like(x)

        BLOCK_M = 16
        BLOCK_N = 16

        if dim == 0:
            # Grid: (1, cdiv(N, BLOCK_N)) — one "m" program loops over all M
            grid = (1, triton.cdiv(N, BLOCK_N))
        else:
            # Grid: (cdiv(M, BLOCK_M), 1) — one "n" program loops over all N
            grid = (triton.cdiv(M, BLOCK_M), 1)

        _count_nonzero_mul_kernel[grid](
            x, out, M, N, dim,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
