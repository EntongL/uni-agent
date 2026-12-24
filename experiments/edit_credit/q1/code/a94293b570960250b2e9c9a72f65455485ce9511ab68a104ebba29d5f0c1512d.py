import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_relu_kernel(
    X, OUT,
    R,                 # repeat_times (scalar)
    B, N,              # input rows, cols
    OBR,               # output rows = B * R
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    r_mask = offs_r < OBR
    c_mask = offs_c < N

    # source row for each output row: out_row // R
    src_r = offs_r // R

    mask = r_mask[:, None] & c_mask[None, :]

    x_ptrs = X + src_r[:, None] * N + offs_c[None, :]
    vals = tl.load(x_ptrs, mask=mask, other=0.0)
    vals = tl.maximum(vals, 0.0)

    out_ptrs = OUT + offs_r[:, None] * N + offs_c[None, :]
    tl.store(out_ptrs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        x = x.contiguous()
        B, N = x.shape
        OBR = B * R

        out = torch.empty((OBR, N), device=x.device, dtype=x.dtype)

        BLOCK_R = 32
        BLOCK_C = 32
        # choose BLOCK_C to cover N in one block if small
        if N <= 32:
            BLOCK_C = 32
        elif N <= 64:
            BLOCK_C = 64
        elif N <= 128:
            BLOCK_C = 128
        else:
            BLOCK_C = 256

        grid = (triton.cdiv(OBR, BLOCK_R), triton.cdiv(N, BLOCK_C))
        _repeat_interleave_relu_kernel[grid](
            x, out,
            R, B, N, OBR,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )
        return out
