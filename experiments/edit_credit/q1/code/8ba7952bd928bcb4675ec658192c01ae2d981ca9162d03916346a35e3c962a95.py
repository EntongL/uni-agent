import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_floor_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    # floor(acos(x)) via monotonic comparison against cos(1), cos(2), cos(3)
    cos1 = 0.5403023058681398
    cos2 = -0.4161468365471424
    cos3 = -0.9899924966004454
    y = tl.where(x >= cos1, 0.0,
        tl.where(x >= cos2, 1.0,
        tl.where(x >= cos3, 2.0, 3.0)))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _acos_floor_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
