import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    neginf = tl.full((BLOCK_SIZE,), float("-inf"), tl.float32)
    res = x == neginf
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = nn.ParameterList(params)

    def forward(self, x):
        numel = x.numel()
        out = torch.empty_like(x)
        if numel > 0:
            BLOCK_SIZE = 256
            grid = (triton.cdiv(numel, BLOCK_SIZE),)
            _isneginf_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
