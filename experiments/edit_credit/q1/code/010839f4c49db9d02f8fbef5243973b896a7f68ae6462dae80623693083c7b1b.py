import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_add_kernel(x_ptr, bias_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        mask = offset + tl.arange(0, BLOCK) < n_elements
        idx = offset + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + idx, mask=mask)
        b = tl.load(bias_ptr + idx, mask=mask)
        out = tl.erf(x) + b
        tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, add_value, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _erf_add_kernel[grid](x, self.bias, out, n_elements, BLOCK=BLOCK)
        return out
