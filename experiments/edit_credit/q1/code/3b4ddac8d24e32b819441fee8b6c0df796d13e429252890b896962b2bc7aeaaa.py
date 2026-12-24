import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_square_kernel(X, Y, n_elements, negative_slope, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    lr = tl.where(x >= 0, x, negative_slope * x)
    y = lr * lr
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int, negative_slope: float = 0.01):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _leaky_relu_square_kernel[grid](x, y, n_elements, self.negative_slope, BLOCK_SIZE=BLOCK_SIZE)
        return y
