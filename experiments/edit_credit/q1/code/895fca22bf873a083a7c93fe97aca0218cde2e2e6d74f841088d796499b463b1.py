import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(X, Out, batch_size, split_size, BLOCK: tl.constexpr):
    # X: (batch_size, 2*split_size)
    # Out: (2, batch_size)  -- per-split mean smooth_l1 loss
    num_splits = 2
    for s in range(num_splits):
        total = tl.zeros((1,), dtype=tl.float32)
        # loop over batch in tiles
        for b0 in range(0, batch_size, BLOCK):
            b = b0 + tl.arange(0, BLOCK)
            mask = b < batch_size
            xi = tl.load(X + b * (2 * split_size) + s * split_size + tl.arange(0, split_size), mask=mask[:, None], other=0.0)
            # random target via hash
            r = tl.abs(xi * 12345.6789)
            r = tl.math.exp(r - tl.math.log(2.0)) - 1.0
            r = tl.math.exp(-tl.math.log1p(r))
            # r in (0,1)
            diff = tl.abs(xi - r)
            loss = tl.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5)
            total += tl.sum(loss, axis=1)
        mean = total / (batch_size * split_size)
        tl.store(Out + s, mean)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        out = torch.empty(2, device=x.device, dtype=torch.float32)
        _smooth_l1_kernel[(1,)](x, out, batch_size, self.split_size, BLOCK=8)
        return out
