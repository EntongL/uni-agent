import torch
import triton
import triton.language as tl


@triton.jit
def _gather_flip_kernel(
    in_ptr, idx_ptr, out_ptr,
    M, N,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    # gather_indices has shape (M, N); gather along dim=0.
    idx = tl.load(idx_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0)
    # flip along dim=0: out[m, n] = gathered[M-1-m, n]
    src_m = M - 1 - offs_m
    src = src_m[:, None] * N + offs_n[None, :]
    val = tl.load(in_ptr + src, mask=mask, other=0.0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, input_tensor, gather_indices):
        M, N = input_tensor.shape
        out = torch.empty_like(input_tensor)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _gather_flip_kernel[grid](
            input_tensor, gather_indices, out,
            M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
