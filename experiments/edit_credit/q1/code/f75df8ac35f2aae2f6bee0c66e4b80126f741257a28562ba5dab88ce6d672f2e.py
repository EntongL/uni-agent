import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(x_ptr, out_ptr, num_cols,
                               BLOCK_COLS: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_COLS)
    mask = cols < num_cols
    x = tl.load(x_ptr + row * num_cols + cols, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    # masked cols contribute 0 to sum since exp(0 - x_max) is masked out
    exp = tl.where(mask, exp, 0.0)
    sum_exp = tl.sum(exp, axis=0)
    log_softmax = tl.log(exp / sum_exp)
    tl.store(out_ptr + row * num_cols + cols, log_softmax, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        x = x.view(x.size(0), -1)
        num_rows = x.size(0)
        num_cols = x.size(1)
        out = torch.empty_like(x)
        BLOCK_COLS = 128
        _clamp_log_softmax_kernel[(num_rows,)](
            x, out, num_cols, BLOCK_COLS=BLOCK_COLS)
        return out
