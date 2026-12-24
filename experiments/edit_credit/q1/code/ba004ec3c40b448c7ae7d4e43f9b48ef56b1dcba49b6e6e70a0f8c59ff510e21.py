import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_add_kernel(x_ptr, param_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    param = tl.load(param_ptr)
    y = x + param
    y = tl.minimum(tl.maximum(y, -1.0), 1.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, param_value):
        super().__init__()
        self.param = nn.Parameter(torch.tensor(param_value))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _hardtanh_add_kernel[grid](x, self.param, out, n_elements, BLOCK=BLOCK)
        return out
