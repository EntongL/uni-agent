import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_kernel(x_ptr, param_ptr, out_ptr, n_elements, param_len, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    p = tl.load(param_ptr + (offs % param_len), mask=mask)
    result = tl.minimum(x, p)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, param_shape):
        super(ModelNew, self).__init__()
        self.param = nn.Parameter(torch.randn(param_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        param_len = self.param.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _min_kernel[grid](x, self.param, out, n_elements, param_len, BLOCK=BLOCK)
        return out
