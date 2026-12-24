import torch
import triton
import triton.language as tl


@triton.jit
def _fused_count_nonzero_mul(X_ptr, Out_ptr,
                             M, N,
                             DIM: tl.constexpr,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Fused kernel: compute count_nonzero along DIM, then multiply with X
    # For DIM=0: reduce along M (rows), count shape (N,), result[i,j] = count[j] * x[i,j]
    # For DIM=1: reduce along N (cols), count shape (M,), result[i,j] = count[i] * x[i,j]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    i_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    j_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    i_mask = i_offsets < M
    j_mask = j_offsets < N
    mask2d = i_mask[:, None] & j_mask[None, :]

    if DIM == 0:
        # We need count[j] = sum over all i of (x[i,j] != 0)
        # Each program with same pid_n but different pid_m computes partial count
        # Then we need a global reduction... this is tricky in a single kernel.
        # Alternative: each program loads the entire column strip for its j range
        # and computes the full count, then multiplies its tile.
        # But that's redundant work. Let's use a different approach:
        # Load the full reduction axis for this block of columns.
        count_acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
        for i_start in range(0, M, BLOCK_M):
            ii = i_start + tl.arange(0, BLOCK_M)
            ii_mask = ii < M
            m2 = ii_mask[:, None] & j_mask[None, :]
            x_tile = tl.load(X_ptr + ii[:, None] * N + j_offsets[None, :], mask=m2, other=0.0)
            count_acc += tl.sum((x_tile != 0).to(tl.int32), axis=0)

        # Now multiply our tile
        x_block = tl.load(X_ptr + i_offsets[:, None] * N + j_offsets[None, :], mask=mask2d, other=0.0)
        result = x_block * count_acc[None, :].to(x_block.dtype)
        tl.store(Out_ptr + i_offsets[:, None] * N + j_offsets[None, :], result, mask=mask2d)
    else:
        # DIM=1: count[i] = sum over all j of (x[i,j] != 0)
        count_acc = tl.zeros((BLOCK_M,), dtype=tl.int32)
        for j_start in range(0, N, BLOCK_N):
            jj = j_start + tl.arange(0, BLOCK_N)
            jj_mask = jj < N
            m2 = i_mask[:, None] & jj_mask[None, :]
            x_tile = tl.load(X_ptr + i_offsets[:, None] * N + jj[None, :], mask=m2, other=0.0)
            count_acc += tl.sum((x_tile != 0).to(tl.int32), axis=1)

        x_block = tl.load(X_ptr + i_offsets[:, None] * N + j_offsets[None, :], mask=mask2d, other=0.0)
        result = x_block * count_acc[:, None].to(x_block.dtype)
        tl.store(Out_ptr + i_offsets[:, None] * N + j_offsets[None, :], result, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        M, N = x.shape
        dim = self.input_shape
        result = torch.empty_like(x)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_count_nonzero_mul[grid](x, result, M, N, DIM=dim, BLOCK_M=BM, BLOCK_N=BN)

        return result
