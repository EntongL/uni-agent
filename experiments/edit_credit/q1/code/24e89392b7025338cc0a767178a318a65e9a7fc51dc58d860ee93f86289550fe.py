import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_square_kernel(x_ptr, out_ptr, n_elements, negative_slope, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.where(x > 0, x, negative_slope * x)
    tl.store(out_ptr + offs, y * y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int, negative_slope: float = 0.01):
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _leaky_relu_square_kernel[grid](
            x, out, n_elements, self.negative_slope, BLOCK=BLOCK
        )
        return out
