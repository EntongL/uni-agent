import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra.cann import libdevice


@triton.jit
def _acos_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK_SIZE, n_elements, num_progs * BLOCK_SIZE):
        block = offset + tl.arange(0, BLOCK_SIZE)
        mask = block < n_elements
        x = tl.load(x_ptr + block, mask=mask)
        a = libdevice.acos(x)
        t = tl.math.tanh(a)
        tl.store(out_ptr + block, t, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _acos_tanh_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
