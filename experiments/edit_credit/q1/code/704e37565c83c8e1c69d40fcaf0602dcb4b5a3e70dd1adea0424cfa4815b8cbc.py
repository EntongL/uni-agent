import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # tanh
    e = tl.exp(2.0 * x)
    tanh_x = (e - 1.0) / (e + 1.0)
    # silu(t) = t * sigmoid(t) = t / (1 + exp(-t))
    e2 = tl.exp(-tanh_x)
    out = tanh_x / (1.0 + e2)
    tl.store(out_ptr + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_tanh_kernel[grid](x_flat, out_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
