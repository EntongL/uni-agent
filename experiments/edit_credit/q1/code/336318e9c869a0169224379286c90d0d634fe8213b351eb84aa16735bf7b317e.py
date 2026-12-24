import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Out, NCOLS: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, NCOLS)
    x = tl.load(X + row * NCOLS + cols)
    x = x - tl.max(x, 0)
    exp = tl.exp(x)
    sm = exp / tl.sum(exp, 0)
    out = tl.sigmoid(sm)
    tl.store(Out + row * NCOLS + cols, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        rows, cols = x.shape
        _softmax_sigmoid_kernel[(rows,)](x, out, cols)
        return out
