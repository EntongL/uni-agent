import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_relu_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.maximum(x, 0)
    result = tl.maximum(result, 0)  # relu
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 4096
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _maximum_relu_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out
