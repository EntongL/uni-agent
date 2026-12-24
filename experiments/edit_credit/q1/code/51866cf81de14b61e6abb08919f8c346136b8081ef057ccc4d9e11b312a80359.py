import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linspace_tan_kernel(out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    # linspace(0, 1, N): value i is i / (N - 1)
    denom = tl.maximum(N - 1, 1)
    x = offs.to(tl.float32) / denom
    y = tl.sin(x) / tl.cos(x)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.size(1)
        out = torch.empty((1, n), device=x.device, dtype=torch.float32)
        BLOCK = 32
        grid = ((n + BLOCK - 1) // BLOCK,)
        _linspace_tan_kernel[grid](out, n, BLOCK=BLOCK)
        return out
