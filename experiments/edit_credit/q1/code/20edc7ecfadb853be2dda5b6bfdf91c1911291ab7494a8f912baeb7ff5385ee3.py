import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def abs_tanh_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    a = tl.abs(x)
    e = tl.exp(2.0 * a)
    result = (e - 1.0) / (e + 1.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(n)
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        abs_tanh_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
