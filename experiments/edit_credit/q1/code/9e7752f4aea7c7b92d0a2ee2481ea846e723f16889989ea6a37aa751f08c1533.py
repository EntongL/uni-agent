import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linspace_tan_kernel(out_ptr, n):
    pid = tl.program_id(0)
    i = pid
    if i < n:
        # torch.linspace(0, 1, n): value = i / (n - 1) for n > 1, else 0
        if n > 1:
            val = i.to(tl.float32) / (n - 1).to(tl.float32)
        else:
            val = tl.zeros((), dtype=tl.float32)
        result = tl.math.sin(val) / tl.math.cos(val)
        tl.store(out_ptr + i, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.size(1)
        out = torch.empty((1, n), device=x.device, dtype=torch.float32)
        grid = (n,)
        _linspace_tan_kernel[grid](out, n)
        return out
