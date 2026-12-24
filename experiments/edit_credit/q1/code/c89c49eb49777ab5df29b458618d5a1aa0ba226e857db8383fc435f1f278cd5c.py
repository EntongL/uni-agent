import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clone_repeat_interleave_kernel(
    x_ptr,
    out_ptr,
    N,   # number of rows in the input (dim 0)
    M,   # elements per row = product of all dims after dim 0 (torch row-major layout)
    R,   # repeat_times (each input row is repeated R times along dim 0)
    BLOCK_SIZE: tl.constexpr,
):
    # torch.repeat_interleave(x, R, dim=0): output row o copies input row (o // R).
    # Both tensors use torch's canonical row-major layout, so each row occupies a
    # contiguous run of M elements. For a flat output offset:
    #   dst_row = offs // (M*R);  dst_col = offs % M
    #   src_row = dst_row // R    ->  src_flat = src_row * M + dst_col
    # (equivalently src_flat = (offs // R) * M + (offs % M)). Values are copied
    # bit-exactly in the original dtype (no arithmetic), so the clone+repeat
    # operator is reproduced exactly.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * M * R
    mask = offs < total

    dst_row = offs // (M * R)
    dst_col = offs % M
    src_row = dst_row // R
    src_flat = src_row * M + dst_col

    val = tl.load(x_ptr + src_flat, mask=mask)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = int(self.repeat_times)
        x = x.contiguous()  # ensure canonical row-major memory order for the kernel
        N = x.shape[0]
        M = x.numel() // N  # product of all dims after dim 0
        out = torch.empty((N * R, *x.shape[1:]), device=x.device, dtype=x.dtype)
        total = N * M * R
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _clone_repeat_interleave_kernel[grid](
            x, out, N, M, R, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
