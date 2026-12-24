import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_tanh_kernel(x_ptr, out_ptr, batch, height, width,
                      BLOCK: tl.constexpr):
    b = tl.program_id(0)
    row = tl.program_id(1)
    if row >= height:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(x_ptr + b * height * width + row * width + cols,
                mask=mask, other=0.0)
    keep = cols >= row
    x = tl.where(keep, x, 0.0)
    y = tl.math.tanh(x)
    tl.store(out_ptr + b * height * width + row * width + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch, height, width = x.shape
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(width)
        grid = (batch, height)
        _triu_tanh_kernel[grid](x, out, batch, height, width, BLOCK=BLOCK)
        return out
