import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_kernel(x_ptr, min_values_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = numel
    base = pid * BLOCK
    for start in range(base, total, nprog * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        xv = tl.load(x_ptr + idx, mask=mask)
        mv = tl.load(min_values_ptr)
        res = tl.minimum(xv, mv)
        tl.store(out_ptr + idx, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, parameter_list, min_values_shape):
        super().__init__()
        self.parameter_list = nn.ParameterList(parameter_list)
        self.min_values = nn.Parameter(torch.randn(min_values_shape))

    def forward(self, x):
        numel = x.numel()
        out = torch.empty_like(x)
        grid = (256,)
        _min_kernel[grid](x, self.min_values, out, numel, BLOCK=4096)
        return out
