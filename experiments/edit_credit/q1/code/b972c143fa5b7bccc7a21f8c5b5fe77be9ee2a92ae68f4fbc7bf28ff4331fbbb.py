import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dropout_isneginf_kernel(X, OUT, N, p, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # Deterministic per-element dropout mask derived from the element index.
    # No RNG state is required, so the kernel is reproducible across calls.
    h = (offs.to(tl.uint64) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9
    h = (h ^ (h >> 27)) * 0x94D049BB133111EB
    h = h ^ (h >> 31)
    keep = (h & 0xFFFFFFFF) < (p * 4294967296.0)
    scale = tl.where(keep, 1.0 / (1.0 - p), 0.0)
    y = x * scale
    isneg = y < 0
    out = tl.where(isneg, 1.0, 0.0)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dropout_prob):
        super().__init__()
        self.p = float(dropout_prob)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _dropout_isneginf_kernel[grid](x, out, N, self.p, BLOCK_SIZE=BLOCK_SIZE)
        return out
