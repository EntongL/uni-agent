import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _expm1_prelu_kernel(x_ptr, weight_ptr, out_ptr, n_elements, num_features, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.exp(x) - 1.0
    w = tl.load(weight_ptr + (offs % num_features), mask=mask)
    result = tl.where(y > 0, y, w * y)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.prelu = nn.PReLU(num_features)

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _expm1_prelu_kernel[grid](x, self.prelu.weight, out, n_elements, self.num_features, BLOCK=BLOCK)
        return out
