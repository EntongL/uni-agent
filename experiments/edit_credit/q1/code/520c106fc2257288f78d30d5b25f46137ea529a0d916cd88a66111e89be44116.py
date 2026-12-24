import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_kernel(X, MINV, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = tl.cdiv(N, BLOCK)
    for i in range(pid, total, nprog):
        off = i * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        x = tl.load(X + off, mask=mask)
        m = tl.load(MINV)
        tl.store(OUT + off, tl.minimum(x, m), mask=mask)


def _launch(x, min_values):
    out = torch.empty_like(x)
    n = x.numel()
    grid = (256,)
    _min_kernel[grid](x, min_values, out, n, BLOCK=4096)
    return out


class ModelNew(nn.Module):
    def __init__(self, parameter_list, min_values_shape):
        super().__init__()
        self.parameter_list = nn.ParameterList(parameter_list)
        self.min_values = nn.Parameter(torch.randn(min_values_shape))

    def forward(self, x):
        return _launch(x, self.min_values)
