import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_sqrt_kernel(X, Out, NCOLS: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * NCOLS
    vals = tl.load(base + tl.arange(0, NCOLS))
    idx = tl.argmax(vals, 0)
    result = tl.sqrt(idx.to(tl.float32))
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
        ncols = x.shape[1]
        _argmax_sqrt_kernel[(x.shape[0],)](x, out, NCOLS=ncols)
        return out
