import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clone_repeat_interleave_kernel(
    x_ptr,
    out_ptr,
    N,                  # number of input rows (dim 0)
    M,                  # elements per row = prod of all dims after dim 0 (contiguous)
    R: tl.constexpr,    # repeat_times
    BLOCK: tl.constexpr,
):
    # Row-major contiguous repeat along dim 0.  For a flat output offset, the
    # source flat offset is computed as:
    #   row  = offs // (M * R)
    #   col  = offs %  M
    #   src  = ((row // R) % N) * M + col
    # i.e. each input row is emitted R consecutive times and the N-row block is
    # tiled over the whole (N*R)-row output.  Values are copied bit-exactly in
    # the original dtype (no arithmetic), so the clone+repeat operator is
    # reproduced exactly.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N * M * R
    mask = offs < total

    row = offs // (M * R)
    col = offs % M
    src = ((row // R) % N) * M + col

    val = tl.load(x_ptr + src, mask=mask)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = int(self.repeat_times)
        x = x.contiguous()
        N = x.shape[0]
        M = x.numel() // N          # prod of all dims after dim 0
        out = torch.empty((N * R, *x.shape[1:]), device=x.device, dtype=x.dtype)
        total = N * M * R
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _clone_repeat_interleave_kernel[grid](x, out, N, M, R=R, BLOCK=BLOCK)
        return out
