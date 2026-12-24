import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _count_positive_and(x_ptr, y_ptr, count_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0) * BLOCK_SIZE
    block_off = block_start + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(x_ptr + block_off, mask=block_mask, other=0.0)
    y = tl.load(y_ptr + block_off, mask=block_mask, other=0.0)
    mask = (x > 0) & (y > 0)
    total = tl.sum(mask.to(tl.int32))
    tl.atomic_add(count_ptr, total)


@triton.jit
def _fill_sorted(count_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    count = tl.load(count_ptr)
    threshold = n_elements - count
    block_start = tl.program_id(0) * BLOCK_SIZE
    block_off = block_start + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    val = tl.where(block_off >= threshold, 1.0, 0.0)
    tl.store(out_ptr + block_off, val, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x, y):
        orig_shape = x.shape
        xf = x.reshape(-1)
        yf = y.reshape(-1)
        n_elements = xf.numel()
        dev = xf.device
        count_buf = torch.zeros(1, device=dev, dtype=torch.int32)
        BLOCK_COUNT = 1024
        grid_count = (triton.cdiv(n_elements, BLOCK_COUNT),)
        _count_positive_and[grid_count](xf, yf, count_buf, n_elements, BLOCK_SIZE=BLOCK_COUNT)
        out = torch.empty(n_elements, device=dev, dtype=xf.dtype)
        BLOCK_FILL = 1024
        grid_fill = (triton.cdiv(n_elements, BLOCK_FILL),)
        _fill_sorted[grid_fill](count_buf, out, n_elements, BLOCK_SIZE=BLOCK_FILL)
        return out.reshape(orig_shape)
