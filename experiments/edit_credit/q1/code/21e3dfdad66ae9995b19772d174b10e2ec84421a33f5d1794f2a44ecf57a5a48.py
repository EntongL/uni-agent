import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_add_kernel(x_ptr, param_ptr, out_ptr, n_elements,
                            BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    p = tl.load(param_ptr + offs, mask=mask)
    y = tl.where(x > 0, x, 0.01 * x)
    tl.store(out_ptr + offs, y + p, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.parameter = nn.Parameter(torch.randn(in_features))

    def forward(self, x):
        x = x.contiguous()
        param = self.parameter.contiguous()
        out = torch.empty_like(x)
        n_elements = out.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _leaky_relu_add_kernel[grid](x, param, out, n_elements, BLOCK)
        return out
