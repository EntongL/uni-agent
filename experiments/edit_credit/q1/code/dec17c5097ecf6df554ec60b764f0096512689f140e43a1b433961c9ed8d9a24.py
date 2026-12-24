import math

import torch
import triton
import triton.language as tl


@triton.jit
def _add_sinc_kernel(x_ptr, y_ptr, alpha, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        shifted = x + alpha
        out = tl.sin(shifted * tl.constexpr(math.pi)) / (shifted * tl.constexpr(math.pi))
        out = tl.where(shifted == 0.0, 1.0, out)
        tl.store(y_ptr + idx, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features, alpha):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _add_sinc_kernel[grid](x, y, self.alpha, n_elements, BLOCK=BLOCK)
        return y
