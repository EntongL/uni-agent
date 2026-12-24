import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_loss_stack_kernel(
    input_ptr, output_ptr,
    SPLIT_SIZE: tl.constexpr,
    BATCH: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program computes the mean smooth_l1_loss for one split.
    # pid 0 -> split 0, pid 1 -> split 1
    pid = tl.program_id(0)
    offset_start = pid * SPLIT_SIZE
    # sum of smooth_l1 over all elements in this split
    total_sum = 0.0
    for i in range(BATCH):
        idx = i * (2 * SPLIT_SIZE) + offset_start + tl.arange(0, BLOCK_SIZE)
        mask = tl.arange(0, BLOCK_SIZE) < SPLIT_SIZE
        x_val = tl.load(input_ptr + idx, mask=mask, other=0.0)
        y_val = tl.load(input_ptr + idx + SPLIT_SIZE, mask=mask, other=0.0)
        diff = tl.abs(x_val - y_val)
        # smooth_l1: 0.5*x^2/beta if |x|<beta else x-0.5*beta (beta=1)
        sl1 = tl.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5)
        total_sum += tl.sum(sl1, axis=0)
    # mean over all elements in this split
    result = total_sum / (BATCH * SPLIT_SIZE)
    tl.store(output_ptr + pid, result)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size
        self._block_size = triton.next_power_of_2(split_size)
        self._batch = 64

    def forward(self, x):
        out = torch.empty(2, device=x.device, dtype=x.dtype)
        batch = x.shape[0]
        grid = (2,)
        _smooth_l1_loss_stack_kernel[grid](
            x, out,
            SPLIT_SIZE=self.split_size,
            BATCH=batch,
            NUM_SPLITS=2,
            BLOCK_SIZE=self._block_size,
        )
        return out
