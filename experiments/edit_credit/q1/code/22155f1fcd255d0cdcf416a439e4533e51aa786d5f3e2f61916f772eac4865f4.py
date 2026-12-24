import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_expm1_kernel(X_ptr, OUT_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask)
    x_ceil = tl.ceil(x)
    # expm1(x) = exp(x) - 1
    res = tl.exp(x_ceil) - 1.0
    tl.store(OUT_ptr + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor_shape = tensor_shape

    def forward(self, x):
        x_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = triton.next_power_of_2(n_elements)
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ceil_expm1_kernel[grid](x_flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x_shape)
