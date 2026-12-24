import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_cumsum_kernel(x_ptr, out_ptr, num_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * num_cols
    # load the whole row (num_cols <= BLOCK)
    cols = tl.arange(0, BLOCK)
    mask = cols < num_cols
    vals = tl.load(x_ptr + base + cols, mask=mask, other=0.0)
    vals = tl.maximum(vals, 0.0)  # relu
    result = tl.cumsum(vals, axis=0)
    tl.store(out_ptr + base + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        num_rows, num_cols = x.shape
        _relu_cumsum_kernel[(num_rows,)](
            x, out, num_cols,
            BLOCK=triton.next_power_of_2(num_cols),
        )
        return out
