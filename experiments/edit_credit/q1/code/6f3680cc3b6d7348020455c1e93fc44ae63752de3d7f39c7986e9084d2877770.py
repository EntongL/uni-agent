import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_logical_and_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    silu = x * tl.sigmoid(x)
    result = tl.where((silu != 0) & (y != 0), 1.0, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _silu_logical_and_kernel[grid](x, y, out, n, BLOCK=BLOCK)
        return out
