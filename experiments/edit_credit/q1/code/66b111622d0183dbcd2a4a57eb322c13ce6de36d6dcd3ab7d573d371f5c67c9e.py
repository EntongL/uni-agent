import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_hardswish_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # leaky_relu with negative_slope=0.01
    x = tl.where(x > 0, x, x * 0.01)
    # hardswish: x * relu6(x + 3) / 6
    y = x * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) / 6.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n_elements, BLOCK),)
        _leaky_relu_hardswish_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
