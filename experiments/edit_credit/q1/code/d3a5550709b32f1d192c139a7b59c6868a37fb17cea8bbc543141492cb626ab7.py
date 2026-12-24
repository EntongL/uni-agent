import math

import torch
import triton
import triton.language as tl


@triton.jit
def _add_sinc_kernel(x_ptr, out_ptr, n_elements, alpha, PI: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, n_programs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        x = x + alpha
        x = tl.sin(x * PI) / (x * PI)
        tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features, alpha):
        super(ModelNew, self).__init__()
        self.alpha = alpha

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _add_sinc_kernel[grid](x, out, n_elements, self.alpha, math.pi, BLOCK=BLOCK)
        return out
