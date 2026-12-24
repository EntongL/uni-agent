import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_isinf_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    # x is a 2D tensor (rows, cols). nonzero returns indices of nonzero elems.
    # isinf of those index ints is always False. So result is all False,
    # shape (num_nonzero, 2). We compute num_nonzero and fill output with False.
    # First pass: count nonzero elements
    count = tl.zeros((), dtype=tl.int32)
    for off in range(0, numel, BLOCK):
        idx = off + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < numel
        vals = tl.load(x_ptr + idx, mask=mask, other=0.0)
        count += tl.sum(tl.where(vals != 0, 1, 0))
    # Store count to a scalar location (out_ptr[0] reused as count storage)
    # Actually we need output shape (count, 2) all False.
    # Store count first, then fill.
    tl.store(out_ptr, count)


@triton.jit
def _fill_false_kernel(out_ptr, count_ptr, BLOCK: tl.constexpr):
    count = tl.load(count_ptr)
    total = count * 2
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        tl.store(out_ptr + idx, tl.zeros((BLOCK,), dtype=tl.int8), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        # Count nonzero elements using a triton kernel
        count_buf = torch.zeros(1, dtype=torch.int32, device=x.device)
        _nonzero_isinf_kernel[(1,)](x, count_buf, numel, BLOCK=1024)
        count = count_buf.item()
        # Result is isinf of integer indices -> all False, shape (count, 2)
        result = torch.zeros((count, 2), dtype=torch.bool, device=x.device)
        if count > 0:
            _fill_false_kernel[(1,)](result, count_buf, BLOCK=1024)
        return result
