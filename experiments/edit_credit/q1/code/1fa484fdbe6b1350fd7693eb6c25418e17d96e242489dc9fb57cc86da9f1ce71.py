import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_clamp_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # stable softplus
    x_sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    x = tl.minimum(x_sp, 1.0)
    x = x * 0.5
    x = tl.minimum(x, 1.0)
    x = x * 2.0
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, expansion_factor):
        super().__init__()
        self.input_size = input_size
        self.expansion_factor = expansion_factor

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _softplus_clamp_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
