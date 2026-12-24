import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(x_ptr, out_ptr,
                          n_rows, n_cols,
                          BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(base + offs, mask=mask)
    is_nan = tl.isnan(x)
    vals = is_nan.to(tl.float32)
    row_max = tl.max(vals, 0)
    exp_vals = tl.exp(vals - row_max)
    denom = tl.sum(exp_vals, 0)
    out = exp_vals / denom
    out_base = out_ptr + row * n_cols
    tl.store(out_base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _isnan_softmax_kernel[(n_rows,)](
            x, out, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
