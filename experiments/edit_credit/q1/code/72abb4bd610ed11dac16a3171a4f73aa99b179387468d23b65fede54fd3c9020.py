import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linspace_tan_kernel(out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # linspace(0, 1, N) -> i / (N - 1) for i in [0, N)
    val = offs.to(tl.float32) / (N - 1).to(tl.float32)
    # tan(x) = sin(x) / cos(x); tl.tan may be unavailable
    val = tl.sin(val) / tl.cos(val)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N = x.size(1)
        out = torch.empty((N,), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _linspace_tan_kernel[grid](out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
