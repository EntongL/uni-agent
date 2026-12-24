import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel(X, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    x = tl.load(X + off, mask=mask)
    s = tl.sigmoid(x)
    res = tl.where(s > 0.5, 1.0, -1.0)
    tl.store(OUT + off, res, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        n = int(x.numel())
        grid = ((n + 8191) // 8192,)
        _kernel[grid](x, out, n, 8192)
        return out
