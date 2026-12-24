import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(X1, W1, Out, N, ROWS, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // ROWS
    col = pid % ROWS
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x1 = tl.load(X1 + offs, mask=mask, other=0.0)
    w1 = tl.load(W1 + row * N + offs, mask=mask, other=0.0)
    res = tl.where(x1 != 0, 1.0, tl.where(w1 != 0, 1.0, 0.0))
    tl.store(Out + row * N + offs, res, mask=mask)


@triton.jit
def _sub_kernel(X2, W2, Out, N, ROWS, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // ROWS
    col = pid % ROWS
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x2 = tl.load(X2 + offs, mask=mask, other=0.0)
    w2 = tl.load(W2 + row * N + offs, mask=mask, other=0.0)
    tl.store(Out + row * N + offs, x2 - w2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))

    def forward(self, x1, x2):
        rows1 = self.weight_1.shape[0]
        n1 = x1.numel()
        rows2 = self.weight_2.shape[0]
        n2 = x2.numel()
        out1 = torch.empty((rows1, n1), device=x1.device, dtype=x1.dtype)
        out2 = torch.empty((rows2, n2), device=x2.device, dtype=x2.dtype)
        _logical_or_kernel[(rows1,)](x1, self.weight_1, out1, n1, rows1, BLOCK=32)
        _sub_kernel[(rows2,)](x2, self.weight_2, out2, n2, rows2, BLOCK=64)
        return out1, out2
