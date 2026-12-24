import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _acos_clamp_min_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = libdevice.acos(x)
    y = libdevice.maximum(y, x + x - x)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
