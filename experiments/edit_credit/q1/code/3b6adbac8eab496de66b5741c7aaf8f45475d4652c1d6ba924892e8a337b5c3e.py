import math

import torch
import triton
import triton.language as tl


@triton.jit
def _add_sinc_kernel(x_ptr, out_ptr, n_elements, alpha, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    base = pid * BLOCK
    for offset in range(0, n_elements, num_programs * BLOCK):
        idx = base + offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        y = x + alpha
        y = tl.sin(y * math.pi) / (y * math.pi)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features, alpha):
        super(ModelNew, self).__init__()
        self.alpha = alpha

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _add_sinc_kernel[grid](x, out, n_elements, self.alpha, BLOCK=BLOCK, num_warps=4)
        return out
