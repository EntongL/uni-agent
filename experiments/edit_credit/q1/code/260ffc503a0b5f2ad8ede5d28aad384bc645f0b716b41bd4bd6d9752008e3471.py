import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_kernel(x_ptr, min_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    n = tl.cdiv(numel, BLOCK)
    for i in range(pid, n, stride):
        offs = i * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask)
        m = tl.load(min_ptr)
        y = tl.minimum(x, m)
        tl.store(out_ptr + offs, y, mask=mask)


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
