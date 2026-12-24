import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_onehot_kernel(
    x_ptr, out_ptr,
    NC,  # num classes (columns)
    BLOCK_NC: tl.constexpr,
):
    row = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_NC)
    x_mask = col_offsets < NC

    # Load the row of x with padding set to -inf
    x_row = tl.load(x_ptr + row * NC + col_offsets, mask=x_mask, other=float('-inf'))

    # Compute softmax along dim=1
    x_max = tl.max(x_row, axis=0)
    x_exp = tl.exp(x_row - x_max)
    x_sum = tl.sum(x_exp, axis=0)
    softmax_row = x_exp / x_sum

    # Argmax of softmax_row with first-occurrence semantics
    # Step 1: get max value
    sm_max = tl.max(softmax_row, axis=0)

    # Step 2: create mask of positions achieving the max
    is_max_f = (softmax_row == sm_max) & x_mask  # True at max positions

    # Step 3: among max positions, pick the smallest column index
    # Set non-max positions to a large value, max positions to their col index
    # Then take min
    large_val = 2147483647  # INT32_MAX
    idx_where_max = tl.where(is_max_f, col_offsets.to(tl.int32), large_val)
    argmax_idx = tl.min(idx_where_max, axis=0)  # smallest col index among maxes

    # Create one-hot: out[row, col] = 1 if col == argmax_idx else 0
    one_hot = (col_offsets.to(tl.int32) == argmax_idx).to(tl.int64)
    one_hot = tl.where(x_mask, one_hot, 0)

    tl.store(out_ptr + row * NC + col_offsets, one_hot, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes, dim):
        super().__init__()
        self.num_classes = num_classes
        self.dim = dim

    def forward(self, x):
        BN, NC = x.shape
        out = torch.empty((BN, NC), dtype=torch.int64, device=x.device)

        BLOCK_NC = triton.next_power_of_2(NC)
        _softmax_onehot_kernel[(BN,)](
            x, out,
            NC,
            BLOCK_NC=BLOCK_NC,
        )
        return out
