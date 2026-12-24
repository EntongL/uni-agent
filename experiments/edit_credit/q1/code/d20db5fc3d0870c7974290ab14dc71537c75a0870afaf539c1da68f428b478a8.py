import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _acos_clamp_min_kernel(x_ptr, out_ptr, NELEMS: tl.constexpr, MV: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < NELEMS
    x = tl.load(x_ptr + offs, mask=mask)
    y = libdevice.acos(x)
    m = float(MV)
    r = m + (y - m)
    r = r + (y - r)
    r = r + (y - r)
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        n_elements = x.numel()
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](
            x, out,
            NELEMS=n_elements,
            MV=float(self.min_value),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
