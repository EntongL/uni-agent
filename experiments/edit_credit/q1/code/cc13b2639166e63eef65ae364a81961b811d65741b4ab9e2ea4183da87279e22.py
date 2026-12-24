import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, Out, ROWS, COLS, BLOCK_SIZE: tl.constexpr):
    # Each program handles one row
    row = tl.program_id(0)
    # Load the entire row
    max_val = -float('inf')
    max_idx = 0
    for i in range(0, COLS, BLOCK_SIZE):
        cols = i + tl.arange(0, BLOCK_SIZE)
        mask = cols < COLS
        vals = tl.load(X + row * COLS + cols, mask=mask, other=-float('inf'))
        row_max = tl.max(vals)
        if row_max > max_val:
            max_val = row_max
            # Find first index in this block where val == row_max
            local_mask = (vals == row_max) & mask
            local_idx = tl.min(tl.where(local_mask, cols, COLS))
            max_idx = local_idx
    result = tl.rsqrt((max_idx + 1).to(Out.dtype) + 1e-10)
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        rows = x.shape[0]
        cols = x.shape[1]
        out = torch.empty(rows, 1, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = min(cols, 256)
        _argmax_rsqrt_kernel[(rows,)](x, out, rows, cols, BLOCK_SIZE)
        if self.keepdim:
            return out
        return out.squeeze(-1)
