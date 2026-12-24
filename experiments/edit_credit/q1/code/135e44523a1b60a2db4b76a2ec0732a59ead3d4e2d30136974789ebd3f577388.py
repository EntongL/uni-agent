import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_min_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # stable softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))
    sp = tl.minimum(sp, 1.0)
    tl.store(OUT + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, expansion_factor):
        super().__init__()
        self.input_size = input_size
        self.expansion_factor = expansion_factor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _softplus_min_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
