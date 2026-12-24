import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_plus_kernel(x_ptr, out_ptr, params_ptr, n_elements, N_PARAMS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    for i in range(N_PARAMS):
        p = tl.load(params_ptr + i)
        y = y + p
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        n_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_plus_kernel[grid](x, out, self.param_list, n_elements, len(self.param_list), BLOCK_SIZE=BLOCK_SIZE)
        return out
