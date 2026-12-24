import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_all_kernel(x_ptr, out_ptr,
                     threshold_value, negative_slope,
                     batch_size, height, width,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    # each program handles one (batch, h) row's width elements? Let's do element per program mapping simpler.
    # We'll treat flattened output of shape (batch_size, 1, height, width)
    # row index covers batch*height combos; each program handles width elements.
    batch_idx = row // height
    h_idx = row % height
    base = (batch_idx * 1 + 0) * height * width + h_idx * width
    block_start = tl.program_id(1) * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < width
    x_val = tl.load(x_ptr + base + offsets, mask=mask)
    relu_val = tl.maximum(x_val, 0)
    cond = relu_val > threshold_value
    result = tl.where(cond, 1.0, 0.0) * negative_slope
    result = tl.maximum(result, 0)
    out_offset = ((batch_idx * 1 + 0) * height + h_idx) * width + offsets
    tl.store(out_ptr + out_offset, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold_value, negative_slope):
        super().__init__()
        self.threshold_value = threshold_value
        self.negative_slope = negative_slope

    def forward(self, x):
        batch_size, C, height, width = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        rows = batch_size * height
        grid = (rows, triton.cdiv(width, BLOCK_SIZE))
        _relu_all_kernel[grid](x, out,
                               self.threshold_value, self.negative_slope,
                               batch_size, height, width,
                               BLOCK_SIZE=BLOCK_SIZE)
        return out
