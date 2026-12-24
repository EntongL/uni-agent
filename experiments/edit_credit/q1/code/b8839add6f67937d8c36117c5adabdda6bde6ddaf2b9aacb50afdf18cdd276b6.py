import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_leaky_relu_kernel(x_ptr, out_ptr, n_elements, leakiness,
                             BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(x_ptr + block_index, mask=block_mask)
    isnan = tl.math.isnan(x)
    # isnan is a bool tensor; True -> 1.0, False -> 0.0
    val_f = isnan.to(tl.float32)
    # LeakyReLU: where(val >= 0, val, leakiness * val)
    # val is only 0.0 or 1.0 here, both >= 0, so LeakyReLU(val) = val
    y = tl.where(val_f >= 0, val_f, leakiness * val_f)
    tl.store(out_ptr + block_index, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, leakiness):
        super().__init__()
        self.leakiness = leakiness

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isnan_leaky_relu_kernel[grid](x, out, n_elements, self.leakiness,
                                       BLOCK_SIZE=BLOCK_SIZE)
        return out
