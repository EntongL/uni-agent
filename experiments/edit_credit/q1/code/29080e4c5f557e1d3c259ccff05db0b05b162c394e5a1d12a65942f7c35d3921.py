import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linspace_tan_kernel(
    out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    # Compute tan(linspace(0, 1, N)) elementwise. The result depends only on N
    # (the feature count) and the device, not on the input values.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    denom = tl.where(N > 1, (N - 1).to(tl.float32), 1.0)
    vals = tl.where(N > 1, offs.to(tl.float32) / denom, 0.0)
    # tan(x) = sin(x) / cos(x); cos(x) > 0 for x in [0, 1] so this is safe.
    result = tl.sin(vals) / tl.cos(vals)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N = x.size(1)
        out = torch.empty((N,), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _linspace_tan_kernel[grid](out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
