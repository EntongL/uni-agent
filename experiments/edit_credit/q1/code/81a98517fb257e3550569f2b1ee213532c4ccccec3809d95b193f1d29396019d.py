import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_abs_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.abs(tl.log(x))
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _log_abs_kernel[grid](x, out, n, BLOCK=block)
        return out
