import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_prelu_kernel(x_ptr, weight_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.floor(x)
    w = tl.load(weight_ptr)
    result = tl.where(x > 0, x, w * x)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_features):
        super().__init__()
        self.num_parameters = num_parameters
        self.in_features = in_features
        self.weight = nn.Parameter(torch.full((num_parameters,), 0.25))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _floor_prelu_kernel[grid](x, self.weight, out, n_elements, BLOCK=BLOCK)
        return out
