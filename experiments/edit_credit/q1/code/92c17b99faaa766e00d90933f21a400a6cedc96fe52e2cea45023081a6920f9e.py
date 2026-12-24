import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_min_kernel(x, out,
                     batch_size, height, width,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.num_programs(0)  # batch index
    col = tl.num_programs(1)  # width index
    # accumulate min over height dimension
    base = x + row * height * width + col
    best = float("inf")
    for h in range(0, height):
        val = tl.load(base + h * width)
        relu_val = tl.maximum(val, 0)
        best = tl.minimum(best, relu_val)
    tl.store(out + row * width + col, best)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, height, width = x.shape
        out = torch.empty((batch_size, width), device=x.device, dtype=x.dtype)
        grid = (batch_size, width)
        _relu_min_kernel[grid](x, out, batch_size, height, width,
                               BLOCK_SIZE=1)
        return out
