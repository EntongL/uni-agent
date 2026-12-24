import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cos_kernel(x_ptr, out_ptr, n_elements, scale_factor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x = tl.clamp(x, -1.0, 1.0)
    y = tl.cos(x * scale_factor)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x = x.contiguous()
        out = out.contiguous()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clamp_cos_kernel[grid](x, out, n_elements, self.scale_factor, BLOCK_SIZE=BLOCK_SIZE)
        return out
