import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(x_ptr, r_ptr, out_ptr, split_size, total_cols, num_splits, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // num_splits
    s = pid % num_splits
    col_start = s * split_size
    offs = col_start + tl.arange(0, BLOCK)
    mask = offs < col_start + split_size
    x_val = tl.load(x_ptr + row * total_cols + offs, mask=mask, other=0.0)
    r_val = tl.load(r_ptr + row * total_cols + offs, mask=mask, other=0.0)
    diff = x_val - r_val
    absdiff = tl.abs(diff)
    loss = tl.where(absdiff < 1.0, 0.5 * diff * diff, absdiff - 0.5)
    result = tl.sum(loss, axis=0) / split_size
    tl.store(out_ptr + row * num_splits + s, result)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        x = x.contiguous()
        r = torch.rand_like(x)
        batch_size = x.shape[0]
        total_cols = x.shape[1]
        num_splits = total_cols // self.split_size
        out = torch.empty((batch_size, num_splits), device=x.device, dtype=torch.float32)
        grid = (batch_size * num_splits,)
        _smooth_l1_kernel[grid](x, r, out, self.split_size, total_cols, num_splits, BLOCK=128)
        return out
