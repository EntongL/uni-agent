import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(
    x_ptr, out_ptr,
    num_rows, num_cols,
    BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_COLS)
    mask = cols < num_cols

    x = tl.load(x_ptr + row * num_cols + cols, mask=mask, other=0.0)
    # NaN detection: NaN != NaN
    isnan_val = (x != x).to(x_ptr.dtype.element_ty)
    # Mask out-of-bounds to 0 so they don't contribute to softmax
    isnan_val = tl.where(mask, isnan_val, 0.0)
    x_max = tl.max(isnan_val, axis=0)
    exp_val = tl.exp(isnan_val - x_max)
    # Zero out-of-bounds in exp_val so sum only counts valid columns
    exp_val = tl.where(mask, exp_val, 0.0)
    sum_exp = tl.sum(exp_val, axis=0)
    result = exp_val / sum_exp
    tl.store(out_ptr + row * num_cols + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        num_rows = x.shape[0]
        num_cols = x.shape[1]
        _isnan_softmax_kernel[(num_rows,)](x, out, num_rows, num_cols, BLOCK_COLS=128)
        return out
