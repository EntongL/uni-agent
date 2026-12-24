import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_relu6_kernel(X, Y, N, DIVISOR, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = x / DIVISOR
    y = tl.minimum(tl.maximum(y, 0.0), 6.0)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, inplace=False):
        super().__init__()
        self.divisor = divisor
        self.relu6 = nn.ReLU6(inplace)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _div_relu6_kernel[grid](x, y, N, self.divisor, BLOCK_SIZE=BLOCK_SIZE)
        return y
