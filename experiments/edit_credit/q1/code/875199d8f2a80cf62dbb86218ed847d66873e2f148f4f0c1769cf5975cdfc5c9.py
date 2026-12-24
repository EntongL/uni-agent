import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_one_hot_kernel(X, Out, N, num_classes: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, num_classes)
    vals = tl.load(X + row * num_classes + cols)
    vals = tl.log(vals + 1.0)
    idx = tl.argmax(vals, axis=0)
    out = tl.where(cols == idx, 1.0, 0.0)
    tl.store(Out + row * num_classes + cols, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        num_classes = x.size(1)
        _log1p_one_hot_kernel[(x.size(0),)](x, out, x.size(0), num_classes)
        return out
