import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel(X, OUT, N, BLOCK):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    x = tl.load(X + off, mask=mask)
    s = tl.sigmoid(x)
    res = tl.where(s > 0.5, 1.0, -1.0).to(OUT.dtype)
    tl.store(OUT + off, res, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        n = int(x.numel())
        block = 4096
        grid = ((n + block - 1) // block,)
        _kernel[grid](x, out, n, block)
        return out
