import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardsigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # tanh(x) using exp
    ex = tl.exp(2.0 * x)
    t1 = (ex - 1.0) / (ex + 1.0)
    # tanh(t1)
    et = tl.exp(2.0 * t1)
    t2 = (et - 1.0) / (et + 1.0)
    # hardsigmoid: clamp(t2 * 0.5 + 1/6, 0, 1)
    result = t2 * 0.5 + 0.16666667
    result = tl.maximum(result, 0.0)
    result = tl.minimum(result, 1.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_hardsigmoid_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
