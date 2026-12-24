import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _acos_clamp_min_kernel(x_ptr, out_ptr, MINV: tl.constexpr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = libdevice.acos(x)
    y = tl.maximum(y, MINV)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim=None, min_value=None):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x, min_value=None):
        if min_value is None:
            min_value = self.min_value
        if min_value is None:
            min_value = -1.0
        minv = float(min_value)
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, out, MINV=minv, N=N, BLOCK_SIZE=BLOCK_SIZE)
        return out
