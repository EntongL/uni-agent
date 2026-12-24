import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_normalize_kernel(x_ptr, out_ptr, n_rows, n_cols, norm_p, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0)
    x = tl.abs(x)
    if norm_p == 1:
        norm = tl.sum(x, axis=0)
    elif norm_p == 2:
        norm = tl.sqrt(tl.sum(x * x, axis=0))
    else:
        norm = tl.sum(tl.power(x, norm_p), axis=0)
        norm = tl.exp(tl.log(norm) / norm_p)
    y = x / norm
    tl.store(out_ptr + row * n_cols + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, norm_p, norm_dim):
        super().__init__()
        self.norm_p = norm_p
        self.norm_dim = norm_dim

    def forward(self, x):
        out = torch.empty_like(x)
        n_rows, n_cols = x.shape
        BLOCK = triton.next_power_of_2(n_cols)
        _abs_normalize_kernel[(n_rows,)](x, out, n_rows, n_cols, self.norm_p, BLOCK=BLOCK)
        return out
