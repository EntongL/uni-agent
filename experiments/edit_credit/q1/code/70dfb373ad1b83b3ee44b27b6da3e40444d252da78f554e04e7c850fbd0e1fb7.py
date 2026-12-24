import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_tanh_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elem
    x = tl.load(x_ptr + offsets, mask=mask)
    e = tl.exp(x)
    em2 = tl.exp(-2.0 * e)
    y = (1.0 - em2) / (1.0 + em2)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _exp_tanh_kernel[grid](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
