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
    # Uses only 32-bit integer ops and a float32 comparison so the kernel
    # compiles on the BiSheng/Ascend backend (no uint64 -> float casts).
    o = offs.to(tl.int32)
    h = (o * 2654435761) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFFFF
    h = (h * 2246822519) & 0xFFFFFFFF
    h = (h ^ (h >> 13)) & 0xFFFFFFFF
    h = (h * 3266489917) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFFFF
    u = h.to(tl.float32) * (1.0 / 4294967296.0)
    keep = u < p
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
