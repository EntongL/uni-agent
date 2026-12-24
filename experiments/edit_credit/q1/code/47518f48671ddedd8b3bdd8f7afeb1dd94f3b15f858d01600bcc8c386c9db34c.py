import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_logsoftmax_kernel(X, Y,
                            num_rows, num_cols,
                            BLOCK_COLS: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_COLS)
    mask = offs < num_cols
    base = X + row * num_cols
    x = tl.load(base + offs, mask=mask)
    # log2
    y = tl.log2(x)
    # log_softmax along cols (dim=1)
    m = tl.max(y, 0)
    # exp(y - m)
    e = tl.exp(y - m)
    s = tl.sum(e, 0)
    log_s = tl.log(s)
    out = y - m - log_s
    yp = Y + row * num_cols
    tl.store(yp + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, dim):
        super().__init__()
        self.num_features = num_features
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        num_rows = x.shape[0]
        num_cols = x.shape[1]
        y = torch.empty_like(x)
        BLOCK_COLS = triton.next_power_of_2(num_cols)
        _log2_logsoftmax_kernel[(num_rows,)](x, y, num_rows, num_cols, BLOCK_COLS=BLOCK_COLS)
        return y
