import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_clamp_kernel(X, OUT, TOTAL, BINS, MINV, MAXV, BLOCK_SIZE: tl.constexpr):
    inv = 1.0 / (MAXV - MINV)
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL
    x = tl.load(X + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    binf = (x - MINV) * inv * BINS
    b = tl.floor(binf).to(tl.int32)
    b = tl.where(x >= MAXV, BINS - 1, b)
    b = tl.where(b < 0, 0, b)
    tl.atomic_add(OUT + b, 1, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        x = x.contiguous()
        total = x.numel()
        out = torch.zeros(self.bins, dtype=torch.int64, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _histc_clamp_kernel[grid](x, out, total, self.bins, self.min_bin, self.max_bin, BLOCK_SIZE)
        return out
