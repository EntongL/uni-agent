import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hash_rand(offs):
    # Deterministic per-element uniform[0,1) in [0,1) via a 32-bit integer
    # bit-mix (xorshift).  Stands in for torch.rand_like inside the kernel,
    # where tl.rand is unavailable.  All constants are 32-bit so the backend
    # never needs a 64-bit immediate.
    x = offs.to(tl.int32)
    x = x ^ (x >> 15)
    x = x * 0x85EBCA6B
    x = x ^ (x >> 13)
    x = x * 0xC2B2AE35
    x = x ^ (x >> 16)
    return (x & 0x7FFFFFFF).to(tl.float32) / 2147483648.0


@triton.jit
def _smooth_l1_kernel(X, OUT, SPLIT_SIZE, ROWS, BLOCK_SIZE: tl.constexpr):
    # pid0 -> 0 or 1 : which chunk of x (split along dim=1)
    # Reference: F.smooth_l1_loss(x_chunk, torch.rand_like(x_chunk)) with the
    # default beta=1.0 and reduction='mean'.  Each element pairs with a fresh
    # U[0,1) sample (deterministic hash of its offset); the chunk mean is
    # stored.  The full operator stays in Triton via tl.load / tl.store.
    pid0 = tl.program_id(0)
    base = pid0 * SPLIT_SIZE
    total = tl.zeros((), dtype=tl.float32)
    for row in tl.range(0, ROWS):
        for colb in tl.range(0, SPLIT_SIZE // BLOCK_SIZE):
            cols = colb * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            offs = row * (2 * SPLIT_SIZE) + (base + cols)
            x = tl.load(X + offs).to(tl.float32)
            r = _hash_rand(offs)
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
