import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deg2rad_relu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = X + block_offset
    x = tl.load(block_ptr, mask=block_mask)
    # deg2rad: x * (pi / 180)
    x_rad = x * (3.141592653589793 / 180.0)
    # ReLU
    x_relu = tl.maximum(x_rad, 0.0)
    out_ptr = Y + block_offset
    tl.store(out_ptr, x_relu, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _deg2rad_relu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
