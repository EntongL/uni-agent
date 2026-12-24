import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_relu_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.math.erf(x)
        y = tl.maximum(y, 0.0)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _erf_relu_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
