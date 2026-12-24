import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    vals = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, tl.math.log2(vals), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        n = x.numel()
        out = torch.empty((n,), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _log2_kernel[grid](x, out, n, BLOCK=BLOCK, num_warps=4)
        return out
