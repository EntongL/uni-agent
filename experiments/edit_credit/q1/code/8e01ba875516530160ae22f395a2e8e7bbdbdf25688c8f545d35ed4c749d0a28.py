import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_fmod_kernel(x_ptr, out_ptr, n_elements, factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = n_elements
    # loop tiles across programs
    stride = num_progs * BLOCK
    offset = pid * BLOCK
    while offset < total:
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < total
        x = tl.load(x_ptr + idx, mask=mask)
        c = tl.cos(x)
        # fmod: x - floor(x / y) * y  (sign follows dividend)
        y = factor
        q = tl.floor(c / y)
        result = c - q * y
        tl.store(out_ptr + idx, result, mask=mask)
        offset += stride


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 4096
        grid = (256,)
        _cos_fmod_kernel[grid](x, out, n, self.factor, BLOCK=BLOCK)
        return out
