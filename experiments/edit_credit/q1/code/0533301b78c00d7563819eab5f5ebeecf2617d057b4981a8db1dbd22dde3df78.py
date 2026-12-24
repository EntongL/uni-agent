import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_kernel(x_ptr, min_values_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, numel, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        x = tl.load(x_ptr + idx, mask=mask)
        m = tl.load(min_values_ptr + tl.arange(0, 1), mask=tl.arange(0, 1) < 1)
        result = tl.minimum(x, m)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, parameter_list, min_values_shape):
        super().__init__()
        self.parameter_list = nn.ParameterList(parameter_list)
        self.min_values = nn.Parameter(torch.randn(min_values_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 8192
        grid = (256,)
        _min_kernel[grid](x, self.min_values, out, numel, BLOCK=BLOCK)
        return out
