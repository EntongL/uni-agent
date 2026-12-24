import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_relu6_kernel(X, Out, n_elements, divisor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = x / divisor
    y = tl.maximum(y, 0.0)
    y = tl.minimum(y, 6.0)
    tl.store(Out + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, inplace=False):
        super().__init__()
        self.divisor = divisor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        x = x.contiguous()
        out = out.contiguous()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _div_relu6_kernel[grid](x, out, n_elements, self.divisor, BLOCK_SIZE=BLOCK_SIZE)
        return out
