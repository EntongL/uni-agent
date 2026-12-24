import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardsigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    # Loop tiles across the whole tensor using the fixed grid.
    for base in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        # tanh(t) = (e^{2t} - 1) / (e^{2t} + 1)
        e1 = tl.exp(2.0 * x)
        t1 = (e1 - 1.0) / (e1 + 1.0)
        e2 = tl.exp(2.0 * t1)
        t2 = (e2 - 1.0) / (e2 + 1.0)
        # hardsigmoid: clamp(x/6 + 0.5, 0, 1)
        y = tl.minimum(tl.maximum(t2 / 6.0 + 0.5, 0.0), 1.0)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _tanh_hardsigmoid_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
