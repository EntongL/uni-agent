import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_tanh_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # Reference: x = exp(x); x = tanh(x)  ->  tanh(exp(x)).
    # Use tl.tanh directly on the exp result; do NOT hand-invert tanh with
    # (e - exp(-e)) / (e + exp(-e)): that identity misbehaves for e < 1
    # (sign flips) and loses precision where exp(-e) underflows, which is
    # exactly what broke the previous candidate.
    e = tl.exp(x)
    y = tl.tanh(e)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _exp_tanh_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
