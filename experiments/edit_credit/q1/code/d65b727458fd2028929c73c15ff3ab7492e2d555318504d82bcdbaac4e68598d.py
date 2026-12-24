import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_hardswish_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    a = tl.atan2(tl.sqrt(tl.maximum(1.0 - x * x, 0.0)), x)
    y = a * tl.minimum(a + 3, 6) / 6
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _acos_hardswish_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
