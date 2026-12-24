import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_rand_like_kernel(x_ptr, rand_ptr, out_ptr, split_size, batch_size,
                                input_size, num_splits, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one split chunk
    # Compute smooth_l1_loss for this chunk across all batch elements
    total = tl.zeros((), dtype=tl.float32)
    count = tl.zeros((), dtype=tl.float32)
    cols = tl.arange(0, BLOCK)
    mask = cols < split_size
    for b in range(0, batch_size):
        idx = b * input_size + pid * split_size + cols
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        r = tl.load(rand_ptr + idx, mask=mask, other=0.0)
        diff = tl.abs(x - r)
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
        # Generate random tensor matching what the reference would produce
        rand = torch.rand_like(x)
        out = torch.empty(num_splits, device=x.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(self.split_size)
        _smooth_l1_rand_like_kernel[(num_splits,)](
            x, rand, out, self.split_size, batch_size, input_size, num_splits,
            BLOCK=BLOCK,
        )
        return out
