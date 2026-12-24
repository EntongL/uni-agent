import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_argmax_onehot_kernel(
    x_ptr, out_ptr,
    num_classes,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < num_classes

    # Load row
    x_row = tl.load(x_ptr + row * num_classes + cols, mask=mask, other=float('-inf'))

    # Softmax along dim=1
    x_max = tl.max(x_row, axis=0)
    x_exp = tl.exp(x_row - x_max)
    x_exp_sum = tl.sum(x_exp, axis=0)
    softmax_row = x_exp / x_exp_sum

    # Argmax along dim=1 (same as argmax of x_row since softmax is monotonic)
    # But to match reference exactly, use softmax_row argmax
    max_val = tl.max(softmax_row, axis=0)
    # Find index of max
    eq_mask = (softmax_row == max_val) & mask
    # argmax returns first occurrence
    # Use a cumulative approach: find the first index where eq_mask is true
    # Trick: multiply by cols, set non-matching to large value, take min
    idx = tl.where(eq_mask, cols, BLOCK_SIZE)
    argmax_idx = tl.min(idx, axis=0)

    # One-hot encode
    onehot = (cols == argmax_idx).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * num_classes + cols, onehot, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes, dim):
        super().__init__()
        self.num_classes = num_classes
        self.dim = dim

    def forward(self, x):
        batch_size = x.shape[0]
        num_classes = self.num_classes
        out = torch.empty((batch_size, num_classes), dtype=torch.int64, device=x.device)

        # Determine block size as next power of 2 >= num_classes
        BLOCK_SIZE = triton.next_power_of_2(num_classes)

        _softmax_argmax_onehot_kernel[(batch_size,)](
            x, out,
            num_classes,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
