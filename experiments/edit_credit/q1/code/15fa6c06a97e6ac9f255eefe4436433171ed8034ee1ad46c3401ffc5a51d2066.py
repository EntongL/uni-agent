import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_sq_kernel(X, OUT, n_elements, NEG_SLOPE,
                          BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    lr = tl.where(x >= 0, x, NEG_SLOPE * x)
    out = lr * lr
    tl.store(OUT + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int, negative_slope: float = 0.01):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _leaky_relu_sq_kernel[grid](x, out, n_elements, self.negative_slope,
                                    BLOCK_SIZE=BLOCK_SIZE)
        return out
