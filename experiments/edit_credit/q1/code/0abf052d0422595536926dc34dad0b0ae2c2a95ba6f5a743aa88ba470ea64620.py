import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_max_kernel(X, Y, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    xt = tl.math.tanh(x)
    out = tl.maximum(xt, 0.5)
    tl.store(Y + offs, out)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _tanh_max_kernel[grid](x, y, BLOCK_SIZE=BLOCK_SIZE)
        return y
