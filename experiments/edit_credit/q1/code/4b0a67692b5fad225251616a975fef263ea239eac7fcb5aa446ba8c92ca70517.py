import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_logical_and_kernel(x_ptr, y_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
    yv = tl.load(y_ptr + offs, mask=mask, other=0)
    xv = tl.minimum(tl.maximum(xv, 0.0), 6.0)
    result = tl.where((xv != 0.0) & (yv != 0), 1, 0)
    tl.store(out_ptr + offs, result.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        numel = x.numel()
        BLOCK = 4096
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _relu6_logical_and_kernel[grid](x, y, out, numel, BLOCK=BLOCK)
        return out
