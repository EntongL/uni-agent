import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def min_sigmoid_kernel(X, Out, N_ROWS, N_COLS, BLOCK_COLS: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_COLS)
    mask = cols < N_COLS
    vals = tl.load(X + row * N_COLS + cols, mask=mask, other=float('inf'))
    result = tl.min(vals)
    out_val = 1.0 / (1.0 + tl.exp(-result))
    tl.store(Out + row, out_val)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        n_rows = x.shape[0]
        n_cols = self.in_features
        block_cols = triton.next_power_of_2(n_cols)
        grid = (n_rows,)
        min_sigmoid_kernel[grid](x, out, n_rows, n_cols, BLOCK_COLS=block_cols)
        return out
