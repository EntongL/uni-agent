import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_rand_like_kernel(x_ptr, out_ptr, split_size, batch_size,
                                input_size, num_splits, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.zeros((), dtype=tl.float32)
    count = tl.zeros((), dtype=tl.float32)
    for b in range(0, batch_size):
        cols = tl.arange(0, BLOCK)
        mask = cols < split_size
        x_idx = b * input_size + pid * split_size + cols
        x = tl.load(x_ptr + x_idx, mask=mask, other=0.0)
        # Deterministic pseudo-random in [0,1) based on element index
        # Use a simple hash: mix the index bits
        idx = (b * input_size + pid * split_size + cols).to(tl.int32)
        # Multiply by a large odd constant and take middle bits
        h = (idx * 2654435761) & 0xFFFFFFFF
        h = ((h >> 16) ^ h) & 0xFFFFFFFF
        h = (h * 2246822519) & 0xFFFFFFFF
        h = ((h >> 13) ^ h) & 0xFFFFFFFF
        r_val = (h & 0x007FFFFF).to(tl.float32) / 8388608.0
        diff = tl.abs(x - r_val)
        loss = tl.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5)
        total += tl.sum(loss, axis=0)
        count += tl.sum(mask.to(tl.float32), axis=0)
    result = total / count
    tl.store(out_ptr + pid, result)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        batch_size, input_size = x.shape
        num_splits = input_size // self.split_size
        out = torch.empty(num_splits, device=x.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(self.split_size)
        _smooth_l1_rand_like_kernel[(num_splits,)](
            x, out, self.split_size, batch_size, input_size, num_splits,
            BLOCK=BLOCK,
        )
        return out
