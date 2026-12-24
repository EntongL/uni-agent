import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(X, Out, batch_size, SPLIT_SIZE: tl.constexpr, BLOCK: tl.constexpr):
    # X: (batch_size, 2*SPLIT_SIZE)
    # Out: (2,)  -- per-split mean smooth_l1 loss
    num_splits = 2
    for s in range(num_splits):
        total = tl.zeros((BLOCK, SPLIT_SIZE), dtype=tl.float32)
        for b0 in range(0, batch_size, BLOCK):
            b = (b0 + tl.arange(0, BLOCK))[:, None]
            mask = ((b0 + tl.arange(0, BLOCK)) < batch_size)[:, None]
            cols = tl.arange(0, SPLIT_SIZE)[None, :]
            xi = tl.load(X + b * (2 * SPLIT_SIZE) + s * SPLIT_SIZE + cols, mask=mask, other=0.0)
            # Generate pseudo-random in (0,1) using a bounded hash
            # Use fractional part of xi * large_prime to get pseudo-random
            t = xi * 156789.0 + 1.0
            r = t - tl.math.floor(t)
            # Ensure r is in (0, 1), avoid exact 0
            r = r * 0.999999 + 0.000001
            diff = tl.abs(xi - r)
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
        out = torch.empty(2, device=x.device, dtype=torch.float32)
        _smooth_l1_kernel[(1,)](x, out, batch_size, SPLIT_SIZE=self.split_size, BLOCK=8)
        return out
