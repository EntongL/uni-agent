import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_tanh_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    ex = tl.exp(x)
    # tanh(ex) computed stably: tanh(v) = 1 - 2/(exp(2v)+1) for v>=0
    # ex = exp(x) > 0 always, so v = ex >= 0
    big = ex > 20.0
    safe_ex = tl.where(big, 20.0, ex)
    e2v = tl.exp(2.0 * safe_ex)
    y = 1.0 - 2.0 / (e2v + 1.0)
    y = tl.where(big, 1.0, y)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _exp_tanh_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
