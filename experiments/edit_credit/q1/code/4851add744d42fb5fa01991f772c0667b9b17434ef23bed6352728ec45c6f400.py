import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_sigmoid_pow_clamp_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.where(x < 0, x * 0.01, x)
    x = tl.sigmoid(x)
    x = x * x
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _leaky_relu_sigmoid_pow_clamp_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
