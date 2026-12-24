import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    xr = tl.maximum(x, 0)
    diff = xr - y
    sq = tl.sum(diff * diff)
    tl.store(out_ptr, sq)


def _launch(x, y, out):
    numel = x.numel()
    BLOCK = 4096
    grid = (triton.cdiv(numel, BLOCK),)
    _relu_mse_kernel[grid](x, y, out, numel, BLOCK=BLOCK)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        numel = x.numel()
        out = torch.empty((), device=x.device, dtype=torch.float64)
        _launch(x, y, out)
        loss = (out / numel).to(x.dtype)
        return loss
