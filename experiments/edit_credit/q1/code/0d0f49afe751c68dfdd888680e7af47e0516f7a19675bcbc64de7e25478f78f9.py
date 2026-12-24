import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_logical_or_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    denom = tl.sum(exp_x, axis=0)
    softmax = exp_x / denom
    # pseudo-random float in [0,1) derived from a deterministic hash of (row, col)
    h = (row * 19349663 + cols.to(tl.int64) * 83492791)
    h = (h * 2654435761 + 1013904223) & 0x7FFFFFFF
    rand_val = h.to(tl.float32) * (1.0 / 2147483648.0)
    out = (softmax != 0) | (rand_val != 0)
    tl.store(out_ptr + row * n_cols + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        out = torch.empty(n_rows, n_cols, device=x.device, dtype=torch.bool)
        _softmax_logical_or_kernel[(n_rows,)](
            x, out, n_rows, n_cols, BLOCK=triton.next_power_of_2(n_cols)
        )
        return out
