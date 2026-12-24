import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_silu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # tanh(x)
    tanh_x = tl.math.tanh(x)
    # silu(tanh(x)) = tanh_x * sigmoid(tanh_x)
    sig = tl.sigmoid(tanh_x)
    y = tanh_x * sig
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x_2d = x.contiguous()
        out_2d = out.view_as(x_2d)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_silu_kernel[grid](x_2d, out_2d, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
