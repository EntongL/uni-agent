import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_argmax_onehot_kernel(
    x_ptr, out_ptr,
    BN,  # batch size (number of rows)
    NC,  # num classes (columns)
    BLOCK_NC: tl.constexpr,
):
    row = tl.program_id(0)
    # Load the row of x
    col_offsets = tl.arange(0, BLOCK_NC)
    x_mask = col_offsets < NC
    x_row = tl.load(x_ptr + row * NC + col_offsets, mask=x_mask, other=float('-inf'))

    # Compute softmax along dim=1 (the class dimension)
    x_max = tl.max(x_row, axis=0)
    x_exp = tl.exp(x_row - x_max)
    x_sum = tl.sum(x_exp, axis=0)
    softmax_row = x_exp / x_sum

    # Argmax along dim=1
    argmax_val = tl.max(softmax_row, axis=0)
    # Find the index of the max
    # Use a comparison approach
    is_max = (softmax_row == argmax_val) & x_mask
    # Get the first index where is_max is true
    # Use cumsum trick: the first max index is where cumsum of is_max == 1
    cumsum_is_max = tl.cumsum(is_max.to(tl.int32), axis=0)
    # The argmax index is where cumsum first becomes 1
    argmax_idx = tl.sum(tl.where(cumsum_is_max == 1, col_offsets, 0), axis=0)

    # Create one-hot: out[row, col] = 1 if col == argmax_idx else 0
    one_hot = (col_offsets == argmax_idx).to(tl.int64)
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
        _softmax_argmax_onehot_kernel[(BN,)](
            x, out,
            BN, NC,
            BLOCK_NC=BLOCK_NC,
        )
        return out
