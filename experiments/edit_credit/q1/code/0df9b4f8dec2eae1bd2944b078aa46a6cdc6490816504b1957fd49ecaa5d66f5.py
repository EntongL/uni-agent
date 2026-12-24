import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_fmod_kernel(x_ptr, out_ptr, n_elements, factor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = n_elements
    for offset in range(pid * BLOCK_SIZE, total, num_progs * BLOCK_SIZE):
        offs = offset + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        x = tl.load(x_ptr + offs, mask=mask)
        c = tl.cos(x)
        q = tl.floor(c / factor)
        result = c - q * factor
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 4096
        grid = (256,)
        _cos_fmod_kernel[grid](x, out, n, self.factor, BLOCK_SIZE=BLOCK_SIZE)
        return out
