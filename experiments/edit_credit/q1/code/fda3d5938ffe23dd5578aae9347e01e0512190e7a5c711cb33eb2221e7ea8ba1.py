import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_add_kernel(x_ptr, bias_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        b = tl.load(bias_ptr + offs, mask=mask)
        y = tl.erf(x) + b
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, add_value, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        bias = self.bias.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (256,)
        _erf_add_kernel[grid](x, bias, out, n, BLOCK=BLOCK, num_warps=4)
        return out
