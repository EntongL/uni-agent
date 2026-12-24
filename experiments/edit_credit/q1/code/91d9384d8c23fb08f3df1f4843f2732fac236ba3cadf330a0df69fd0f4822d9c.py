import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    re = tl.load(X + offs * 2, mask=mask)
    im = tl.load(X + offs * 2 + 1, mask=mask)
    r = tl.exp(re)
    ce = r * tl.cos(im)
    si = r * tl.sin(im)
    tl.store(Out + offs, ce, mask=mask)
    tl.store(Out + N + offs, si, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        N = x.numel()
        out = torch.empty((2,) + shape, dtype=x.real.dtype, device=x.device)
        xv = x.view(torch.float32)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](xv, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
