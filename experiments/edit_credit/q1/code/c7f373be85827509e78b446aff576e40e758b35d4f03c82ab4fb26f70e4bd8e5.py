import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_fmod_kernel(x_ptr, out_ptr, n_elements, factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = tl.cdiv(n_elements, BLOCK)
    for i in range(pid, total, nprog):
        offs = i * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.cos(x)
        ratio = y / factor
        q = tl.where(ratio >= 0, tl.floor(ratio), tl.ceil(ratio))
        result = y - q * factor
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _cos_fmod_kernel[grid](x, out, n_elements, self.factor, BLOCK=BLOCK)
        return out
