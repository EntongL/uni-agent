import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_prelu_kernel(x_ptr, weight_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sin(x)
    w = tl.load(weight_ptr)
    result = tl.where(s > 0, s, w * s)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        self._ref_prelu = nn.PReLU(num_parameters=num_parameters)
        self.weight = nn.Parameter(self._ref_prelu.weight)

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sin_prelu_kernel[grid](x, self.weight, out, n_elements, BLOCK=BLOCK)
        return out
