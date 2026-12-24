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
    # tanh(tanh(x)) then hardsigmoid
    t1 = tl.math.tanh(x)
    t2 = tl.math.tanh(t1)
    # hardsigmoid: clamp(1/6 + x/2, 0, 1)
    result = tl.minimum(tl.maximum(t2 / 2.0 + 1.0 / 6.0, 0.0), 1.0)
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
