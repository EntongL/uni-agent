import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardsigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # tanh via exp: tanh(z) = (e^{2z} - 1) / (e^{2z} + 1)
    def _tanh(z):
        e = tl.exp(2.0 * z)
        return (e - 1.0) / (e + 1.0)

    t1 = _tanh(x)
    t2 = _tanh(t1)
    # hardsigmoid: clamp(0.2 * x + 0.5, 0, 1)
    hs = 0.2 * t2 + 0.5
    hs = tl.maximum(tl.minimum(hs, 1.0), 0.0)
    tl.store(out_ptr + offsets, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_hardsigmoid_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
