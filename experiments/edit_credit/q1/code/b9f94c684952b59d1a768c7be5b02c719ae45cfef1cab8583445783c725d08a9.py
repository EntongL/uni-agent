import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_leaky_relu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr, negative_slope):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(x_ptr + block_index, mask=block_mask)
    is_nan = tl.isnan(x)
    # is_nan is bool -> float: True=1.0, False=0.0
    val = is_nan.to(tl.float32)
    # LeakyReLU on val: val>=0 -> val, val<0 -> val*negative_slope
    # val is 0 or 1, both >=0, so result = val
    y = tl.where(val >= 0, val, val * negative_slope)
    tl.store(out_ptr + block_index, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, leakiness):
        super().__init__()
        self.leakiness = leakiness

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isnan_leaky_relu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE, negative_slope=self.leakiness)
        return out
