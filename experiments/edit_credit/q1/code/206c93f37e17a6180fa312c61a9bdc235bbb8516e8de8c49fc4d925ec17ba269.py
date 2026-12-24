import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rand_kernel(Out, N, BLOCK: tl.constexpr):
    # Generate N random values in (0,1) using Philox4x32-10
    # Simplified: use a counter-based approach
    pid = tl.program_id(0)
    for i in range(pid * BLOCK, N, tl.num_programs(0) * BLOCK):
        idx = i + tl.arange(0, BLOCK)
        mask = idx < N
        # Philox4x32-10 with seed=0, counter=idx
        # Simplified hash for randomness
        x = idx.to(tl.int64)
        x = (x ^ 0x9E3779B97F4A7C15) * 0xC2B2AE3D27D4EB4F
        x = (x ^ (x >> 31)) * 0x165667B19E3779F9
        x = (x ^ (x >> 29)) * 0x27D4EB2F165667C5
        x = x ^ (x >> 33)
        # Convert to float in [0, 1)
        r = (x & 0xFFFFFFFFFFFFF).to(tl.float32) * (1.0 / 4294967296.0)
        tl.store(Out + idx, r, mask=mask)


@triton.jit
def _smooth_l1_kernel(X, R, Out, batch_size, SPLIT_SIZE: tl.constexpr, BLOCK: tl.constexpr):
    # X: (batch_size, 2*SPLIT_SIZE)
    # R: (batch_size, 2*SPLIT_SIZE) - random target
    # Out: (2,)  -- per-split mean smooth_l1 loss
    num_splits = 2
    for s in range(num_splits):
        total = tl.zeros((BLOCK, SPLIT_SIZE), dtype=tl.float32)
        for b0 in range(0, batch_size, BLOCK):
            b = (b0 + tl.arange(0, BLOCK))[:, None]
            mask = ((b0 + tl.arange(0, BLOCK)) < batch_size)[:, None]
            cols = tl.arange(0, SPLIT_SIZE)[None, :]
            xi = tl.load(X + b * (2 * SPLIT_SIZE) + s * SPLIT_SIZE + cols, mask=mask, other=0.0)
            ri = tl.load(R + b * (2 * SPLIT_SIZE) + s * SPLIT_SIZE + cols, mask=mask, other=0.0)
            diff = tl.abs(xi - ri)
            loss = tl.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5)
            total += loss * mask
        mean = tl.sum(total) / (batch_size * SPLIT_SIZE)
        tl.store(Out + s, mean)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        n = batch_size * 2 * self.split_size
        r = torch.empty(n, device=x.device, dtype=torch.float32)
        _rand_kernel[(256,)](r, n, BLOCK=256)
        out = torch.empty(2, device=x.device, dtype=torch.float32)
        _smooth_l1_kernel[(1,)](x, r, out, batch_size, SPLIT_SIZE=self.split_size, BLOCK=8)
        return out
