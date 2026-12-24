import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(X, OUT, SPLIT_SIZE, ROWS, BLOCK_SIZE: tl.constexpr):
    # pid0 -> 0 or 1 : which chunk of x (split along dim=1)
    # Reference: F.smooth_l1_loss(x_chunk, torch.rand_like(x_chunk)) with the
    # default beta=1.0 and reduction='mean'.  Each element pairs with a fresh
    # U[0,1) sample drawn by the canonical Triton RNG (tl.rand) using a
    # deterministic per-element offset and a fixed seed; the chunk mean is
    # stored.  The full operator stays in Triton via tl.load / tl.store.
    pid0 = tl.program_id(0)
    base = pid0 * SPLIT_SIZE
    total = tl.zeros((), dtype=tl.float32)
    for row in tl.range(0, ROWS):
        for colb in tl.range(0, SPLIT_SIZE // BLOCK_SIZE):
            cols = colb * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            offs = (row * (2 * SPLIT_SIZE) + (base + cols)).to(tl.int32)
            x = tl.load(X + offs).to(tl.float32)
            r = tl.rand(offs, 1234567)
            d = tl.abs(x - r)
            q = tl.where(d < 1.0, 0.5 * d * d, d - 0.5)
            total += tl.sum(q, axis=0)
    val = total / (ROWS * SPLIT_SIZE)
    tl.store(OUT + pid0, val)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        S = self.split_size
        out = torch.empty((2,), dtype=torch.float32, device=x.device)
        RB = 64
        _smooth_l1_kernel[(2,)](x, out, S, B, BLOCK_SIZE=RB)
        return out
