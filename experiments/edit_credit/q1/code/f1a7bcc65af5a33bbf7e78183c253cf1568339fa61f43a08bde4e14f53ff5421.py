import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_expm1_kernel(X_PTR, OUT_PTR, n_elements,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_PTR + offsets, mask=mask)
    x_ceil = tl.ceil(x)
    # expm1(x) = exp(x) - 1
    res = tl.exp(x_ceil) - 1.0
    tl.store(OUT_PTR + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor_shape = tensor_shape

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ceil_expm1_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
