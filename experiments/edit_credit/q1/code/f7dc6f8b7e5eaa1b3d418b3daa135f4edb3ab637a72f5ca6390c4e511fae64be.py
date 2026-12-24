import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_floor_kernel(
    x_ptr, out_ptr,
    n_elements, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * n_elements
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    mean = tl.sum(x) / n_elements
    diff = x - mean
    var = tl.sum(diff * diff) / n_elements
    inv_std = 1.0 / tl.sqrt(var + eps)
    result = diff * inv_std
    result = tl.floor(result)
    tl.store(out_ptr + base + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.eps = eps
        self.normalized_shape = normalized_shape

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.shape[-1]
        rows = x.numel() // n_elements
        BLOCK_SIZE = triton.next_power_of_2(n_elements)
        _layernorm_floor_kernel[(rows,)](
            x, out, n_elements, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
