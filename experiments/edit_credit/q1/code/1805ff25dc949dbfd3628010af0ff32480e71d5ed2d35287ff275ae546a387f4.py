import torch
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_mul_kernel(X_ptr, OUT_ptr,
                              M, N,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Each program handles one column block of size BLOCK_N
    # Loops over all M rows to count nonzeros along dim 0, then writes result

    pid_n = tl.program_id(0)
    col_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Count nonzeros along dim 0 for each column in this block
    count_int = tl.zeros((BLOCK_N,), dtype=tl.int32)

    for m_start in range(0, M, BLOCK_M):
        row_offsets = m_start + tl.arange(0, BLOCK_M)
        x_tile = tl.load(X_ptr + row_offsets[:, None] * N + col_offsets[None, :])
        nonzero_mask = (x_tile != 0).to(tl.int32)
        col_count = tl.sum(nonzero_mask, axis=0)
        count_int += col_count

    # Write result: x[i,j] * count[j]
    for m_start in range(0, M, BLOCK_M):
        row_offsets = m_start + tl.arange(0, BLOCK_M)
        x_tile = tl.load(X_ptr + row_offsets[:, None] * N + col_offsets[None, :])
        result = x_tile * count_int[None, :].to(x_tile.dtype)
        tl.store(OUT_ptr + row_offsets[:, None] * N + col_offsets[None, :], result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        M = int(x.shape[0])
        N = int(x.shape[1])
        OUT = torch.empty_like(x)
        BLOCK_N = 128
        BLOCK_M = 64
        num_col_blocks = N // BLOCK_N
        _count_nonzero_mul_kernel[(num_col_blocks,)](x, OUT, M, N,
                                        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return OUT
