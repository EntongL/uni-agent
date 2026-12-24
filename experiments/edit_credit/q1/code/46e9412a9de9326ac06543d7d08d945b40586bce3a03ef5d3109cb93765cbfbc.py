import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    xv = tl.load(x_ptr + offs, mask=mask)
    yv = tl.load(y_ptr + offs, mask=mask)
    xr = tl.maximum(xv, 0.0)
    diff = xr - yv
    total = tl.sum(diff * diff)
    tl.store(out_ptr, total / numel)


def _launch(x, y, out):
    numel = x.numel()
    BLOCK = 4096
    grid = ((numel + BLOCK - 1) // BLOCK,)
    _relu_mse_kernel[grid](x, y, out, numel, BLOCK=BLOCK)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), device=x.device, dtype=torch.float32)
        _launch(x, y, out)
        return out
