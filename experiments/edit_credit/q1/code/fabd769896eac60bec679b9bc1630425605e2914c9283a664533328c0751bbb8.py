import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
    e = tl.exp(2.0 * x)
    tanh_x = (e - 1.0) / (e + 1.0)
    # sigmoid(tanh_x) = 1 / (1 + exp(-tanh_x))
    result = 1.0 / (1.0 + tl.exp(-tanh_x))
    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_sigmoid_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
