import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_clamp_scale_kernel(Xp, Op, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(Xp + offs, mask=mask)
    e = tl.exp(x)
    sp = tl.log1p(e)
    sp = tl.where(x > 20.0, x, sp)
    y = tl.minimum(sp, 1.0)
    y = y * 0.5
    y = tl.minimum(y, 1.0)
    y = y * 2.0
    tl.store(Op + offs, y, mask=mask)


def _run(x, BLOCK):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, BLOCK),)
    _softplus_clamp_scale_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_size, expansion_factor):
        super().__init__()
        self.input_size = input_size
        self.expansion_factor = expansion_factor

    def forward(self, x):
        return _run(x, 1024)
