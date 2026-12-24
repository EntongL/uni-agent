import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_sum_kernel(X, Out, ROWS, COLS, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_ptr = X + row * COLS
    col_offsets = tl.arange(0, BLOCK_SIZE)
    # Loop over columns in tiles of BLOCK_SIZE
    total = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for start in tl.range(0, COLS, BLOCK_SIZE):
        mask = (start + col_offsets) < COLS
        vals = tl.load(x_ptr + start + col_offsets, mask=mask)
        total += vals
    # Reduce the block to a scalar
    result = tl.sum(total)
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        orig_shape = x.shape
        x_2d = x.view(x.size(0), -1)
        ROWS = x_2d.size(0)
        COLS = x_2d.size(1)
        out = torch.empty(ROWS, device=x.device, dtype=x_2d.dtype)
        BLOCK_SIZE = triton.next_power_of_2(COLS)
        # Cap BLOCK_SIZE to avoid excessive register usage
        if BLOCK_SIZE > 65536:
            BLOCK_SIZE = 65536
        _row_sum_kernel[(ROWS,)](x_2d, out, ROWS, COLS, BLOCK_SIZE=BLOCK_SIZE)
        return out
