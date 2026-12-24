import torch
import triton
import triton.language as tl


@triton.jit
def _gather_flip_1d(
    in_ptr, idx_ptr, out_ptr,
    N, D,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    # out[n] = input[ idx[ N-1-n ] ]
    src = N - 1 - offs
    src_ok = (src >= 0) & (src < N)
    idx = tl.load(idx_ptr + src, mask=src_ok, other=0)
    val = tl.load(in_ptr + idx, mask=mask & (idx < D), other=0.0)
    tl.store(out_ptr + offs, val, mask=mask)


@triton.jit
def _gather_flip_2d(
    in_ptr, idx_ptr, out_ptr,
    M, N, D,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    # out[m, n] = input[ idx[ M-1-m, n ], n ]
    src_m = M - 1 - offs_m
    src_ok = (src_m >= 0) & (src_m < M)
    idx = tl.load(idx_ptr + src_m[:, None] * N + offs_n[None, :],
                  mask=src_ok[:, None] & mask_n[None, :], other=0)
    val = tl.load(in_ptr + idx * D + offs_n[None, :],
                  mask=mask & (idx < D), other=0.0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, input_tensor, gather_indices):
        out = torch.empty_like(input_tensor)
        ndim = input_tensor.dim()
        if ndim == 1:
            N = input_tensor.shape[0]
            D = 1
            BLOCK = 128
            grid = (triton.cdiv(N, BLOCK),)
            _gather_flip_1d[grid](input_tensor, gather_indices, out, N, D, BLOCK=BLOCK)
        else:
            M, N = input_tensor.shape
            D = N
            BLOCK_M = 16
            BLOCK_N = 16
            grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
            _gather_flip_2d[grid](input_tensor, gather_indices, out, M, N, D,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
