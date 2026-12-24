import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_relu_kernel(x_ptr, out_ptr, add_value, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.maximum(x + add_value, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, add_value):
        super().__init__()
        self.add_value = add_value

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _add_relu_kernel[grid](x, out, self.add_value, numel, BLOCK=BLOCK)
        return out
