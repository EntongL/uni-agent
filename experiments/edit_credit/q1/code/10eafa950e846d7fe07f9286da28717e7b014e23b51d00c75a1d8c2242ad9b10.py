import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_expm1_kernel(X_ptr, OUT_ptr, n_elements,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask)
    x_ceil = tl.ceil(x)
    y = tl.exp(x_ceil) - 1.0
    tl.store(OUT_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor_shape = tensor_shape

    def forward(self, x):
        x = x.contiguous()
        OUT = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ceil_expm1_kernel[grid](x, OUT, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return OUT
