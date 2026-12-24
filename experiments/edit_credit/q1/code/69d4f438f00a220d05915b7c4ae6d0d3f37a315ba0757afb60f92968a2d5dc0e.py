import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_leakyrelu_kernel(x_ptr, out_ptr, n_elements, negative_slope,
                            BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(x_ptr + block_index, mask=block_mask)
    isnan_mask = tl.isnan(x)
    xf = isnan_mask.to(tl.float32)
    # LeakyReLU: value >= 0 -> value, else value * negative_slope
    y = tl.where(xf >= 0, xf, xf * negative_slope)
    tl.store(out_ptr + block_index, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, leakiness):
        super().__init__()
        self.negative_slope = leakiness

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isnan_leakyrelu_kernel[grid](x, out, n_elements, self.negative_slope,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out
