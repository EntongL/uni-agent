import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_leakyrelu_kernel(x_ptr, out_ptr, n_elements, leakiness,
                            BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(x_ptr + block_index, mask=block_mask)
    isnan_val = (x != x)  # NaN comparison
    fval = tl.where(isnan_val, 1.0, 0.0).to(tl.float32)
    y = tl.where(fval >= 0, fval, leakiness * fval)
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
        _isnan_leakyrelu_kernel[grid](x, out, n_elements, self.leakiness,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out
