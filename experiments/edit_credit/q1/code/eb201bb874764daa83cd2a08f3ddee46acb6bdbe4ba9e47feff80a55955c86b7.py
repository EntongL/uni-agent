import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_loss_kernel(
    x_ptr, r_ptr, output_ptr,
    SPLIT_SIZE: tl.constexpr,
    BATCH: tl.constexpr,
    TOTAL_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # pid 0 -> split 0 (cols 0..SPLIT_SIZE-1), pid 1 -> split 1 (cols SPLIT_SIZE..2*SPLIT_SIZE-1)
    pid = tl.program_id(0)
    col_start = pid * SPLIT_SIZE
    total_sum = 0.0
    for i in range(BATCH):
        idx = i * TOTAL_COLS + col_start + tl.arange(0, BLOCK_SIZE)
        mask = tl.arange(0, BLOCK_SIZE) < SPLIT_SIZE
        x_val = tl.load(x_ptr + idx, mask=mask, other=0.0)
        r_val = tl.load(r_ptr + idx, mask=mask, other=0.0)
        diff = tl.abs(x_val - r_val)
        sl1 = tl.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5)
        total_sum += tl.sum(sl1, axis=0)
    result = total_sum / (BATCH * SPLIT_SIZE)
    tl.store(output_ptr + pid, result)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size
        self._block_size = triton.next_power_of_2(split_size)

    def forward(self, x):
        batch = x.shape[0]
        total_cols = x.shape[1]
        # Generate random values matching reference RNG consumption pattern
        # Reference: torch.rand_like on two (batch, split_size) tensors
        r = torch.rand(batch, total_cols, device=x.device, dtype=x.dtype)
        out = torch.empty(2, device=x.device, dtype=x.dtype)
        grid = (2,)
        _smooth_l1_loss_kernel[grid](
            x, r, out,
            SPLIT_SIZE=self.split_size,
            BATCH=batch,
            TOTAL_COLS=total_cols,
            BLOCK_SIZE=self._block_size,
        )
        return out
