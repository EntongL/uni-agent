import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_min_kernel(X, Indices, Out, ROWS, IDX_N,
                             BLOCK_IDX: tl.constexpr, BLOCK_ROWS: tl.constexpr):
    row = tl.program_id(0)
    if row >= ROWS:
        return
    idx = tl.load(Indices + tl.arange(0, BLOCK_IDX))
    row_ptr = X + row * IDX_N
    vals = tl.load(row_ptr + idx)
    tl.store(Out + row, tl.min(vals))


class ModelNew(nn.Module):
    def __init__(self, input_dim, index_dim):
        super().__init__()
        self.index_dim = index_dim

    def forward(self, x, indices):
        rows = x.shape[0]
        idx_n = x.shape[1]
        out = torch.empty(rows, dtype=x.dtype, device=x.device)
        BLOCK_IDX = triton.next_power_of_2(self.index_dim)
        grid = (rows,)
        _index_select_min_kernel[grid](
            x, indices, out, rows, idx_n,
            BLOCK_IDX=BLOCK_IDX, BLOCK_ROWS=1,
        )
        return out
