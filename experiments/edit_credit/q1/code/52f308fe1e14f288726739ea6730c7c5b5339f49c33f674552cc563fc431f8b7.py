import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clone_repeat_interleave_kernel(
    x_ptr,
    out_ptr,
    N,          # number of rows in the input
    M,          # elements per row (product of all dims after dim 0)
    R,          # repeat_times (repeats each row R times along dim 0)
    BLOCK_SIZE: tl.constexpr,
):
    # torch.repeat_interleave(x, R, dim=0): output row o copies input row (o // R).
    # Each program handles one contiguous BLOCK_SIZE chunk of the flattened
    # (row-major) output. For a given flat offset the source flat offset is
    #   src = (dst // (M*R)) * M + (dst % M)
    # which equals  (dst // R) * M + (dst % M)  (row o <- row o // R).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * M * R
    mask = offs < total

    dst_row = offs // (M * R)
    dst_col = offs % M
    src_row = dst_row // R
    src_flat = src_row * M + dst_col

    val = tl.load(x_ptr + src_flat, mask=mask, other=0.0)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        R = self.repeat_times
        N = x.shape[0]
        M = x.numel() // N
        out = torch.empty((N * R, *x.shape[1:]), device=x.device, dtype=x.dtype)
        total = N * M * R
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _clone_repeat_interleave_kernel[grid](
            x, out, N, M, R, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
