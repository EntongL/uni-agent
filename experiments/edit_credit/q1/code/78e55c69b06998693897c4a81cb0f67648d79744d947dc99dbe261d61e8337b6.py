import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_min_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    acos_x = 1.5707963267948966 - tl.asin(x)
    result = tl.minimum(acos_x, y)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _acos_min_kernel[grid](x, y, out, n_elements, BLOCK=BLOCK)
        return out
