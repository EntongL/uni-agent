import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_leaky_relu_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    # relu then leaky_relu (default negative_slope=0.01)
    x = tl.maximum(x, 0.0)
    y = tl.where(x > 0.0, x, 0.01 * x)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _relu_leaky_relu_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out
