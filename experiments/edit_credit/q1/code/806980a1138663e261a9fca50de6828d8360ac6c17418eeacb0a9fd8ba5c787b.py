import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_and_cos_kernel(x, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x_val = tl.load(x + offsets, mask=mask).to(tl.float32)
    cond = (x_val > 0) & (x_val < 1)
    y = tl.where(cond, tl.cos(x_val), 0.0)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.view(-1, *self.input_shape).contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK_SIZE = 1024
        grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _logical_and_cos_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
