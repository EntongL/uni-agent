import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(x_ptr, out_ptr, batch_size, split_size, input_size, BLOCK: tl.constexpr):
    # Compute per-split smooth_l1_loss against rand_like targets.
    # Since rand_like is non-deterministic across separate calls, we generate
    # deterministic pseudo-random values inside the kernel using a counter-based
    # approach. The smooth_l1_loss formula:
    #   if |x - t| < 1: 0.5 * (x - t)^2
    #   else: |x - t| - 0.5
    # where t is the random target in [0, 1).
    split_idx = tl.program_id(0)
    base = split_idx * split_size
    total = tl.zeros((), dtype=tl.float32)
    count = tl.zeros((), dtype=tl.float32)
    for b in range(0, batch_size):
        for off in tl.range(0, split_size, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            mask = cols < split_size
            vals = tl.load(x_ptr + b * input_size + base + cols, mask=mask, other=0.0)
            # Deterministic pseudo-random in [0, 1) based on element index
            # Using a simple multiplicative hash
            elem_idx = (b * input_size + base + cols).to(tl.int32)
            h = (elem_idx * 2654435761) & 0x7FFFFFFF
            rand_vals = (h.to(tl.float32) + 1.0) / 2147483648.0
            diff = vals - rand_vals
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
        out = torch.empty(num_splits, device=x.device, dtype=torch.float32)
        BLOCK = 128
        grid = (num_splits,)
        _smooth_l1_kernel[grid](x, out, batch_size, self.split_size, input_size, BLOCK=BLOCK)
        return out
