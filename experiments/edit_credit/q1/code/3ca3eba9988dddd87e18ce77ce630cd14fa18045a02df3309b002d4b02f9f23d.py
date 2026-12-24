import torch
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_dim0(X_ptr, Count_ptr,
                        M, N,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_n = tl.program_id(0)
    j_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    j_mask = j_offsets < N

    count_acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for i_start in range(0, M, BLOCK_M):
        i_offsets = i_start + tl.arange(0, BLOCK_M)
        i_mask = i_offsets < M
        mask2d = i_mask[:, None] & j_mask[None, :]
        x_block = tl.load(X_ptr + i_offsets[:, None] * N + j_offsets[None, :], mask=mask2d, other=0.0)
        nonzero = (x_block != 0).to(tl.int32)
        count_acc += tl.sum(nonzero, axis=0)

    tl.store(Count_ptr + j_offsets, count_acc.to(tl.int64), mask=j_mask)


@triton.jit
def _count_nonzero_dim1(X_ptr, Count_ptr,
                        M, N,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    i_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    i_mask = i_offsets < M

    count_acc = tl.zeros((BLOCK_M,), dtype=tl.int32)
    for j_start in range(0, N, BLOCK_N):
        j_offsets = j_start + tl.arange(0, BLOCK_N)
        j_mask = j_offsets < N
        mask2d = i_mask[:, None] & j_mask[None, :]
        x_block = tl.load(X_ptr + i_offsets[:, None] * N + j_offsets[None, :], mask=mask2d, other=0.0)
        nonzero = (x_block != 0).to(tl.int32)
        count_acc += tl.sum(nonzero, axis=1)

    tl.store(Count_ptr + i_offsets, count_acc.to(tl.int64), mask=i_mask)


@triton.jit
def _mul_broadcast_dim0(X_ptr, Count_ptr, Out_ptr,
                        M, N,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    i_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    j_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    i_mask = i_offsets < M
    j_mask = j_offsets < N
    mask2d = i_mask[:, None] & j_mask[None, :]

    x_block = tl.load(X_ptr + i_offsets[:, None] * N + j_offsets[None, :], mask=mask2d, other=0.0)
    count_block = tl.load(Count_ptr + j_offsets, mask=j_mask, other=0)
    result = x_block * count_block[None, :].to(x_block.dtype)
    tl.store(Out_ptr + i_offsets[:, None] * N + j_offsets[None, :], result, mask=mask2d)


@triton.jit
def _mul_broadcast_dim1(X_ptr, Count_ptr, Out_ptr,
                        M, N,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    i_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    j_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    i_mask = i_offsets < M
    j_mask = j_offsets < N
    mask2d = i_mask[:, None] & j_mask[None, :]

    x_block = tl.load(X_ptr + i_offsets[:, None] * N + j_offsets[None, :], mask=mask2d, other=0.0)
    count_block = tl.load(Count_ptr + i_offsets, mask=i_mask, other=0)
    result = x_block * count_block[:, None].to(x_block.dtype)
    tl.store(Out_ptr + i_offsets[:, None] * N + j_offsets[None, :], result, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        M, N = x.shape
        dim = self.input_shape

        if dim == 0:
            count_size = N
        else:
            count_size = M

        count = torch.empty(count_size, device=x.device, dtype=torch.int64)
        result = torch.empty_like(x)

        BM, BN = 64, 64

        if dim == 0:
            grid_c = (triton.cdiv(N, BN),)
            _count_nonzero_dim0[grid_c](x, count, M, N, BLOCK_M=BM, BLOCK_N=BN)
            grid_m = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            _mul_broadcast_dim0[grid_m](x, count, result, M, N, BLOCK_M=BM, BLOCK_N=BN)
        else:
            grid_c = (triton.cdiv(M, BM),)
            _count_nonzero_dim1[grid_c](x, count, M, N, BLOCK_M=BM, BLOCK_N=BN)
            grid_m = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            _mul_broadcast_dim1[grid_m](x, count, result, M, N, BLOCK_M=BM, BLOCK_N=BN)

        return result
