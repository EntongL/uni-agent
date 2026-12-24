import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linspace_tan_kernel(out_ptr, n, BLOCK: tl.constexpr):
    # out[i] = tan(i / (n - 1)) for i in [0, n)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    vals = offs.to(tl.float32) / (n - 1)
    result = tl.math.sin(vals) / tl.math.cos(vals)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.size(1)
        out = torch.empty((1, n), device=x.device, dtype=torch.float32)
        BLOCK = 128
        grid = ((n + BLOCK - 1) // BLOCK,)
        _linspace_tan_kernel[grid](out, n, BLOCK=BLOCK)
        return out
