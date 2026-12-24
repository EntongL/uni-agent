import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(x_ptr, out_ptr, split_size, total_cols, num_splits, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one (row, split) pair
    row = pid // num_splits
    s = pid % num_splits
    col_start = s * split_size
    acc = tl.zeros((), dtype=tl.float32)
    count = 0
    for col in range(col_start, col_start + split_size, BLOCK):
        offs = col + tl.arange(0, BLOCK)
        mask = offs < col_start + split_size
        val = tl.load(x_ptr + row * total_cols + offs, mask=mask, other=0.0)
        absval = tl.abs(val)
        # smooth l1: 0.5*x^2 if |x|<1 else |x|-0.5
        loss = tl.where(absval < 1.0, 0.5 * val * val, absval - 0.5)
        acc += tl.sum(loss, axis=0)
        count += tl.sum(mask.to(tl.float32), axis=0)
    result = acc / count
    tl.store(out_ptr + row * num_splits + s, result)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        total_cols = x.shape[1]
        num_splits = total_cols // self.split_size
        out = torch.empty((batch_size, num_splits), device=x.device, dtype=torch.float32)
        grid = (batch_size * num_splits,)
        _smooth_l1_kernel[grid](x, out, self.split_size, total_cols, num_splits, BLOCK=128)
        return out
