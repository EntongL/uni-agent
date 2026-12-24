import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Y,
                            n_rows, n_cols,
                            BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * n_cols
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(X + base + offs, mask=mask)
    x_max = tl.max(x, 0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, 0)
    sm = exp / denom
    # sigmoid
    y = tl.sigmoid(sm)
    tl.store(Y + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, dim):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dim = dim

    def forward(self, x):
        y = torch.empty_like(x)
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _softmax_sigmoid_kernel[(n_rows,)](x, y, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return y
