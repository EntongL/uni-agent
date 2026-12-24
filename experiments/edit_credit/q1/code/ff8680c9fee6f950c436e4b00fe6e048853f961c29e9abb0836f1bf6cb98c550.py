import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardsigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # tanh via exp: tanh(x) = (exp(2x)-1)/(exp(2x)+1)
    ex = tl.exp(2.0 * x)
    t1 = (ex - 1.0) / (ex + 1.0)
    et = tl.exp(2.0 * t1)
    t2 = (et - 1.0) / (et + 1.0)
    # hardsigmoid: clamp(t2/2 + 1/6, 0, 1)
    result = t2 * 0.5 + (1.0 / 6.0)
    result = tl.maximum(result, 0.0)
    result = tl.minimum(result, 1.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.zeros(x.shape, dtype=x.dtype, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 4096
        grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _tanh_hardsigmoid_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
