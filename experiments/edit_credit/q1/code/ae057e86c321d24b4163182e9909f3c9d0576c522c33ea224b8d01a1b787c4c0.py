import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(X, OUT, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    xptr = X + row * BLOCK_SIZE + offs
    x = tl.load(xptr)
    x = tl.clamp(x, 0.0, 1.0)
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    out = tl.log(e / s)
    tl.store(OUT + row * BLOCK_SIZE + offs, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.view(x.size(0), -1)
        M = x.size(0)
        N = x.size(1)
        out = torch.empty_like(x)
        _clamp_log_softmax_kernel[(M,)](x, out, BLOCK_SIZE=N)
        return out
