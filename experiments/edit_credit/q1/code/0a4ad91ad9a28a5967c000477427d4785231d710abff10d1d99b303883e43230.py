import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_argmax_onehot_kernel(X, Out,
                                   M, N,
                                   num_classes: tl.constexpr,
                                   BLOCK_N: tl.constexpr):
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    n_mask = cols < N

    # Load row
    x_ptrs = X + row_idx * N + cols
    x_vals = tl.load(x_ptrs, mask=n_mask, other=float('-inf'))

    # Softmax along dim=1 (row-wise)
    x_max = tl.max(x_vals, axis=0)
    x_exp = tl.exp(x_vals - x_max)
    x_sum = tl.sum(x_exp, axis=0)
    softmax_vals = x_exp / x_sum

    # Argmax of softmax (same as argmax of x since softmax is monotonic)
    # But to match reference exactly, argmax of softmax_vals
    sm_max = tl.max(softmax_vals, axis=0)
    is_max = (softmax_vals == sm_max) & n_mask
    # First occurrence argmax: min column index among max positions
    argmax_idx = tl.min(tl.where(is_max, cols, BLOCK_N), axis=0)

    # One-hot encode
    oh_cols = tl.arange(0, BLOCK_N)
    oc_mask = oh_cols < num_classes
    one_hot = (oh_cols == argmax_idx).to(tl.int64)
    out_ptrs = Out + row_idx * num_classes + oh_cols
    tl.store(out_ptrs, one_hot, mask=oc_mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes, dim):
        super().__init__()
        self.num_classes = num_classes
        self.dim = dim

    def forward(self, x):
        M, N = x.shape
        num_classes = self.num_classes
        # Next power of 2 for BLOCK_N
        BLOCK_N = triton.next_power_of_2(max(N, num_classes))
        out = torch.empty((M, num_classes), dtype=torch.int64, device=x.device)
        grid = (M,)
        _softmax_argmax_onehot_kernel[grid](
            x, out, M, N,
            num_classes=num_classes,
            BLOCK_N=BLOCK_N,
        )
        return out
