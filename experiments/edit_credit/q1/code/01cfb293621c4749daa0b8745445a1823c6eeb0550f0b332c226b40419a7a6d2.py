import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_sum_kernel(X, OUT,
                    n_rows, n_cols,
                    BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    # column offsets
    col_offsets = tl.arange(0, BLOCK_SIZE)
    # mask for columns
    col_mask = col_offsets < n_cols

    # load row
    x_ptr = X + row_idx * n_cols + col_offsets
    x_vals = tl.load(x_ptr, mask=col_mask, other=0.0)

    # sum along columns
    row_sum = tl.sum(x_vals, axis=0)

    # store result
    out_ptr = OUT + row_idx
    tl.store(out_ptr, row_sum)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.view(x.size(0), -1)
        n_rows = x.size(0)
        n_cols = x.size(1)

        out = torch.empty(n_rows, device=x.device, dtype=x.dtype)

        # Choose block size as next power of 2 >= n_cols
        BLOCK_SIZE = triton.next_power_of_2(n_cols)

        _row_sum_kernel[(n_rows,)](x, out, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)

        return out
