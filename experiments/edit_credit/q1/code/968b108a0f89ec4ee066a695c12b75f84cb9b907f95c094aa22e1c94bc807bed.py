import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_min_kernel(x_ptr, weight_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # PReLU weight is a single scalar (num_parameters=1)
    w = tl.load(weight_ptr)
    prelu = tl.where(x > 0, x, w * x)
    result = tl.minimum(prelu, x)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, num_features):
        super().__init__()
        self.num_parameters = num_parameters
        self.num_features = num_features
        self.weight = nn.Parameter(torch.ones(num_parameters))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _prelu_min_kernel[grid](x, self.weight, out, n_elements, BLOCK=BLOCK)
        return out
