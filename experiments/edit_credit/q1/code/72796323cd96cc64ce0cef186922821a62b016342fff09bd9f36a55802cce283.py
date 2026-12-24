import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_or_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    softmax = e / tl.sum(e, axis=0)
    # deterministic uniform in [0,1) derived from a per-element LCG hash
    seed = (row.to(tl.int64) * 73856093 + cols.to(tl.int64) * 19349663) & 0xFFFFFFFF
    h = (seed * 1103515245 + 12345) & 0x7FFFFFFF
    rand_val = h.to(tl.float32) * (1.0 / 2147483648.0)
    result = (softmax != 0) | (rand_val != 0)
    tl.store(out_ptr + row * n_cols + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.contiguous()
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        out = torch.empty(n_rows, n_cols, device=x.device, dtype=torch.bool)
        _softmax_or_kernel[(n_rows,)](x, out, n_cols, BLOCK=triton.next_power_of_2(n_cols))
        return out
