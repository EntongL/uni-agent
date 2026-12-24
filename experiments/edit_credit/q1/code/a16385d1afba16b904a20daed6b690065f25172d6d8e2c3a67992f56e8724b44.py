import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    xr = tl.maximum(x, 0.0)
    diff = xr - y
    loss = tl.sum(diff * diff) / numel
    tl.store(out_ptr, loss)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        numel = x.numel()
        out = torch.empty((), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _relu_mse_kernel[grid](x, y, out, numel, BLOCK=BLOCK)
        return out
