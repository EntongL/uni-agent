import math

import torch
import triton
import triton.language as tl


@triton.jit
def _add_sinc_kernel(x_ptr, y_ptr, alpha, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    base = pid * BLOCK
    while base < n_elements:
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        v = x + alpha
        # torch.sinc(x) = sin(pi*x) / (pi*x), with sinc(0) = 1
        pi = 3.1415926535897932384626433832795028841971693993751058209749445923078164
        arg = pi * v
        s = tl.where(v == 0.0, 1.0, tl.sin(arg) / arg)
        tl.store(y_ptr + offs, s, mask=mask)
        base += npg * BLOCK


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features, alpha):
        super(ModelNew, self).__init__()
        self.alpha = alpha

    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (256,)
        _add_sinc_kernel[grid](x, y, self.alpha, n, BLOCK=BLOCK)
        return y
