import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fixed tile for the per-row reduction loop. Chosen as a compile-time constant
# so no host-side min()/next_power_of_2() is needed to size the grid or block.
_TILE: tl.constexpr = 1024


@triton.jit
def _row_sum_kernel(x_ptr, out_ptr, row_len):
    row = tl.program_id(0).to(tl.int64)
    base = x_ptr + row * row_len
    ety = x_ptr.dtype.element_ty
    acc = tl.zeros((), dtype=ety)
    offs = tl.arange(0, _TILE)
    # Loop over the row in fixed tiles, masking only the final (partial) tile.
    for start in tl.range(0, row_len, _TILE):
        col = start + offs
        mask = col < row_len
        vals = tl.load(base + col, mask=mask, other=0.0)
        acc += tl.sum(vals)
    tl.store(out_ptr + row, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x2 = x.view(x.size(0), -1)
        M = int(x2.size(0))
        N = int(x2.size(1))
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        # One program per output row; each reduces its row of N elements.
        _row_sum_kernel[(M,)](x2, out, N)
        return out
