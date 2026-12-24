import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_softplus_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # ReLU6: clamp(x, 0, 6)
    x = tl.maximum(tl.minimum(x, 6.0), 0.0)
    # softplus: log(1 + exp(x))
    y = tl.log(1.0 + tl.exp(x))
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu6_softplus_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
