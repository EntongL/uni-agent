import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_sigmoid_kernel(X, OUT, n_rows, in_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < in_features
    base = X + row * in_features
    vals = tl.load(base + offs, mask=mask, other=float("inf"))
    m = tl.min(vals, axis=0)
    s = tl.sigmoid(m)
    tl.store(OUT + row, s)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        n_rows = x.shape[0]
        in_features = x.shape[1]
        out = torch.empty((n_rows,), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(in_features)
        _min_sigmoid_kernel[(n_rows,)](x, out, n_rows, in_features, BLOCK=BLOCK)
        return out
