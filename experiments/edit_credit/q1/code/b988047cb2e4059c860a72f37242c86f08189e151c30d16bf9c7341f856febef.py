import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(x_ptr, rand0_ptr, rand1_ptr, out_ptr, batch_size, split_size, BLOCK: tl.constexpr):
    # x: [batch_size, 2*split_size]
    # rand0: [batch_size, split_size] - random for first split
    # rand1: [batch_size, split_size] - random for second split
    # out: [2]
    split_idx = tl.program_id(0)
    total = tl.zeros((), dtype=tl.float32)
    count = tl.zeros((), dtype=tl.float32)
    for b in range(0, batch_size):
        for off in tl.range(0, split_size, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            mask = cols < split_size
            if split_idx == 0:
                vals = tl.load(x_ptr + b * (2 * split_size) + cols, mask=mask, other=0.0)
                rands = tl.load(rand0_ptr + b * split_size + cols, mask=mask, other=0.0)
            else:
                vals = tl.load(x_ptr + b * (2 * split_size) + split_size + cols, mask=mask, other=0.0)
                rands = tl.load(rand1_ptr + b * split_size + cols, mask=mask, other=0.0)
            diff = vals - rands
            adiff = tl.abs(diff)
            loss = tl.where(adiff < 1.0, 0.5 * diff * diff, adiff - 0.5)
            total += tl.sum(tl.where(mask, loss, 0.0))
            count += tl.sum(tl.where(mask, 1.0, 0.0))
    result = total / count
    tl.store(out_ptr + split_idx, result)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        batch_size, input_size = x.shape
        num_splits = input_size // self.split_size
        # Generate random values matching reference's RNG consumption pattern
        # Reference: torch.rand_like(xi) for each xi of shape [batch_size, split_size]
        rand0 = torch.rand(batch_size, self.split_size, device=x.device, dtype=x.dtype)
        rand1 = torch.rand(batch_size, self.split_size, device=x.device, dtype=x.dtype)
        out = torch.empty(num_splits, device=x.device, dtype=torch.float32)
        BLOCK = 128
        grid = (num_splits,)
        _smooth_l1_kernel[grid](x, rand0, rand1, out, batch_size, self.split_size, BLOCK=BLOCK)
        return out
