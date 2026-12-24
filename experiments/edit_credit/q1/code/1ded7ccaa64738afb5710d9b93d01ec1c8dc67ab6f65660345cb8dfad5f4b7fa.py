import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_from_isneginf_kernel(x_ptr, o_ptr, N_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N_elem
    x = tl.load(x_ptr + offsets, mask=mask)
    isneginf = (x == float('-inf'))
    val = tl.where(isneginf, 1.0, 0.0)
    # sigmoid(val) = 1 / (1 + exp(-val))
    negexp = tl.exp(-val)
    y = 1.0 / (1.0 + negexp)
    tl.store(o_ptr + offsets, y.to(x.dtype), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        o = torch.empty_like(x)
        N_elem = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N_elem, BLOCK_SIZE),)
        _sigmoid_from_isneginf_kernel[grid](x, o, N_elem, BLOCK_SIZE=BLOCK_SIZE)
        return o
