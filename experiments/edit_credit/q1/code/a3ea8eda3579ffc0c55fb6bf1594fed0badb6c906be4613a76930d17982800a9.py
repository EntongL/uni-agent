import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_isinf_fused(x_ptr, out_ptr, count_ptr, numel, BLOCK: tl.constexpr):
    # Count nonzero elements in x
    count = tl.zeros((), dtype=tl.int32)
    for off in range(0, numel, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        vals = tl.load(x_ptr + idx, mask=mask, other=0.0)
        count += tl.sum(tl.where(vals != 0, 1, 0).to(tl.int32))
    # Store count
    tl.store(count_ptr, count)
    # Fill output buffer (pre-allocated to max size numel*2) with False
    # Only the first count*2 entries matter; rest are garbage but we mask them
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
        count_buf = torch.empty(1, dtype=torch.int32, device=x.device)
        # Allocate max possible output: (numel, 2) bools
        out_buf = torch.empty((numel, 2), dtype=torch.bool, device=x.device)
        _nonzero_isinf_fused[(1,)](x, out_buf, count_buf, numel, BLOCK=1024)
        count = count_buf.item()
        return out_buf[:count, :]
