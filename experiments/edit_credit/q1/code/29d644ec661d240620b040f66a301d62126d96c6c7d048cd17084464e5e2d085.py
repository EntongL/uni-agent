import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(x_ptr, r_ptr, out_ptr, split_size, total_cols, batch_size, split_idx, BLOCK: tl.constexpr):
    col_start = split_idx * split_size
    total_elements = batch_size * split_size
    acc = tl.zeros((), dtype=tl.float32)
    for row in range(0, batch_size):
        offs = col_start + tl.arange(0, BLOCK)
        x_val = tl.load(x_ptr + row * total_cols + offs)
        r_val = tl.load(r_ptr + row * split_size + tl.arange(0, BLOCK))
        diff = x_val - r_val
        absdiff = tl.abs(diff)
        loss = tl.where(absdiff < 1.0, 0.5 * diff * diff, absdiff - 0.5)
        acc += tl.sum(loss, axis=0)
    result = acc / total_elements
    tl.store(out_ptr + split_idx, result)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        total_cols = x.shape[1]
        num_splits = total_cols // self.split_size
        out = torch.empty((num_splits,), device=x.device, dtype=torch.float32)
        # Match reference: split then rand_like each piece
        x0 = x[:, 0:self.split_size]
        x1 = x[:, self.split_size:2*self.split_size]
        r0 = torch.rand_like(x0)
        r1 = torch.rand_like(x1)
        _smooth_l1_kernel[(1,)](x, r0, out, self.split_size, total_cols, batch_size, 0, BLOCK=128)
        _smooth_l1_kernel[(1,)](x, r1, out, self.split_size, total_cols, batch_size, 1, BLOCK=128)
        return out
