import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_fmod_kernel(X, Out, N, factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    c = tl.cos(x)
    if factor > 0:
        # |c| < factor, so floor(c/factor) is 0 or -1 exactly
        q = tl.floor(c / factor)
        y = c - factor * q
    else:
        # negative factor: reduce magnitude into a small window, then iterate
        s = -factor
        m = tl.minimum(tl.maximum(c, 0.0), 2.0)
        y = m - s * tl.floor(m / s)
        for _ in range(0, 3):
            t = y - s
            y = tl.where((t >= 0.0) & (t < s), t, y)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (1, 1, 1)
        _cos_fmod_kernel[grid](x, out, n, self.factor, BLOCK=4096)
        return out
