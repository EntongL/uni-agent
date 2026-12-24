import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linspace_tan_kernel(OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    if N > 1:
        v = offs.to(tl.float32) * (1.0 / (N - 1))
    else:
        v = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    out = tl.sin(v) / tl.cos(v)
    tl.store(OUT + offs, out, mask=mask)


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
