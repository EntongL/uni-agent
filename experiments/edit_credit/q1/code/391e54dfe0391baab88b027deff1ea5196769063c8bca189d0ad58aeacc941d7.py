import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(X1, W1, OUT1, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X1 + offs, mask=mask)
    w = tl.load(W1 + offs, mask=mask)
    out = tl.minimum(tl.maximum(x, 0), tl.maximum(w, 0))
    tl.store(OUT1 + offs, out, mask=mask)


@triton.jit
def _sub_kernel(X2, W2, OUT2, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X2 + offs, mask=mask)
    w = tl.load(W2 + offs, mask=mask)
    tl.store(OUT2 + offs, x - w, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))
        self._out1 = None
        self._out2 = None

    def forward(self, x1, x2):
        out1 = torch.empty((self.weight_1.shape[0], x1.shape[0]),
                           device=x1.device, dtype=x1.dtype)
        out2 = torch.empty((self.weight_2.shape[0], x2.shape[0]),
                           device=x2.device, dtype=x2.dtype)
        _logical_or_kernel[(1,)](x1, self.weight_1, out1, x1.numel(), BLOCK=4096)
        _sub_kernel[(1,)](x2, self.weight_2, out2, x2.numel(), BLOCK=4096)
        return out1, out2
