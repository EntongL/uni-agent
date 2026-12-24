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
    # Deterministic in-kernel uniform draw in U(0,1) over the whole output tile,
    # matching the reference's torch.rand(batch, input_features).
    offset = row * n_cols + cols
    y = tl.rand(0, offset)
    result = (softmax > 0) | (y > 0)
    tl.store(out_ptr + row * n_cols + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        _softmax_or_kernel[(n_rows,)](x, out, n_cols, BLOCK=128)
        return out
