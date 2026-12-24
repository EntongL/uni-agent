import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_maximum_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_idx = block_start + tl.arange(0, BLOCK_SIZE)
    mask = block_idx < n_elements
    x = tl.load(x_ptr + block_idx, mask=mask)
    y = tl.load(y_ptr + block_idx, mask=mask)
    mx = tl.maximum(x, y)
    # SiLU(t) = t * sigmoid(t) = t / (1 + exp(-t))
    silu = mx / (1.0 + tl.exp(-mx))
    tl.store(out_ptr + block_idx, silu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_maximum_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
