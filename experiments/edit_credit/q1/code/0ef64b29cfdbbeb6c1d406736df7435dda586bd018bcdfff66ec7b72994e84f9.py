import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Flatten(x1, start_dim=1, end_dim=-1) then per-sample cosine similarity
#   out[b] = <x1[b,:], x2[b,:]> / (||x1[b,:]|| * ||x2[b,:]||)
#
# For shape (B, C, H, W)  ->  flattened row length D = C*H*W, batch = B.
# The row of the flattened tensor for sample b is exactly the contiguous
# segment [b*D, (b+1)*D) of the original contiguous tensor, so we can load
# the original tensor directly with flat offsets (no actual flatten copy).
# ---------------------------------------------------------------------------


@triton.jit
def _cosine_kernel(X1, X2, OUT, B, D, TILES_PER_ROW, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * D

    d11 = tl.zeros((), dtype=tl.float32)
    d22 = tl.zeros((), dtype=tl.float32)
    d12 = tl.zeros((), dtype=tl.float32)

    off = tl.arange(0, BLOCK_SIZE)
    for t in tl.range(0, TILES_PER_ROW):
        idx = base + t * BLOCK_SIZE + off
        x1 = tl.load(X1 + idx).to(tl.float32)
        x2 = tl.load(X2 + idx).to(tl.float32)
        d11 += tl.sum(x1 * x1)
        d22 += tl.sum(x2 * x2)
        d12 += tl.sum(x1 * x2)

    denom = tl.sqrt(d11) * tl.sqrt(d22)
    denom = tl.maximum(denom, 1e-12)
    val = d12 / denom
    tl.store(OUT + row, val)


class ModelNew(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x1, x2):
        B = x1.shape[0]
        D = x1.numel() // B
        dev = x1.device

        if not x1.is_contiguous():
            x1 = x1.contiguous()
        if not x2.is_contiguous():
            x2 = x2.contiguous()

        out = torch.empty(B, device=dev, dtype=x1.dtype)

        BLOCK_SIZE = 1024
        tiles = (D + BLOCK_SIZE - 1) // BLOCK_SIZE
        if tiles > 32768:
            BLOCK_SIZE = 2048
            tiles = (D + BLOCK_SIZE - 1) // BLOCK_SIZE
        if tiles > 32768:
            BLOCK_SIZE = 4096
            tiles = (D + BLOCK_SIZE - 1) // BLOCK_SIZE

        _cosine_kernel[(B,)](x1, x2, out, B, D, tiles, BLOCK_SIZE=BLOCK_SIZE)
        return out
