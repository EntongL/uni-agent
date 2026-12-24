import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_where_kernel(
    x_ptr,
    out_ptr,
    num_rows,
    num_cols,
    temperature,
    threshold,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < num_cols
    x = tl.load(x_ptr + row * num_cols + cols, mask=mask, other=float('-inf'))
    x = x / temperature
    x = x - tl.max(x, axis=0)
    exp = tl.exp(x)
    denom = tl.sum(exp, axis=0)
    s = exp / denom
    out = tl.where(s > threshold, s, 0.0)
    tl.store(out_ptr + row * num_cols + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, threshold, temperature):
        super(ModelNew, self).__init__()
        self.temperature = temperature
        self.threshold = threshold
        self.input_features = input_features

    def forward(self, x):
        out = torch.empty_like(x)
        num_rows = x.shape[0]
        num_cols = x.shape[1]
        BLOCK_N = triton.next_power_of_2(num_cols)
        _softmax_where_kernel[(num_rows,)](
            x,
            out,
            num_rows,
            num_cols,
            self.temperature,
            self.threshold,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
