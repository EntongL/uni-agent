import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_cumsum_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    # x: (M, N), cumsum along dim 0 (rows)
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    # Load first row, round
    row0 = tl.load(x_ptr + cols, mask=mask, other=0.0)
    acc = tl.round(row0)
    tl.store(out_ptr + cols, acc, mask=mask)
    for m in range(1, M):
        val = tl.load(x_ptr + m * N + cols, mask=mask, other=0.0)
        acc += tl.round(val)
        tl.store(out_ptr + m * N + cols, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        _round_cumsum_kernel[grid](x, out, M, N, BLOCK=BLOCK)
        return out
