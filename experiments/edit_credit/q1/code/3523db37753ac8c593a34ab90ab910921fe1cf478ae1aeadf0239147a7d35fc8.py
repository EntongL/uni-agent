import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(x_ptr, rand_ptr, out_ptr, batch_size, split_size, input_size, BLOCK: tl.constexpr):
    # out has shape [num_splits]
    # x has shape [batch_size, input_size]
    # rand_ptr has shape [batch_size, input_size] (same layout as x)
    split_idx = tl.program_id(0)
    base = split_idx * split_size
    total = tl.zeros((), dtype=tl.float32)
    count = tl.zeros((), dtype=tl.float32)
    for b in range(0, batch_size):
        for off in tl.range(0, split_size, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            mask = cols < split_size
            vals = tl.load(x_ptr + b * input_size + base + cols, mask=mask, other=0.0)
            rands = tl.load(rand_ptr + b * input_size + base + cols, mask=mask, other=0.0)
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
        # Generate random values matching the reference's pattern:
        # reference does torch.rand_like(xi) for each split xi separately
        # We need to match the exact RNG consumption pattern
        splits = torch.split(x, self.split_size, dim=1)
        rand_splits = [torch.rand_like(xi) for xi in splits]
        rand = torch.cat(rand_splits, dim=1)
        out = torch.empty(num_splits, device=x.device, dtype=torch.float32)
        BLOCK = 128
        grid = (num_splits,)
        _smooth_l1_kernel[grid](x, rand, out, batch_size, self.split_size, input_size, BLOCK=BLOCK)
        return out
