import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _row_any_kernel(X, Out, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * n_cols
    acc = tl.zeros((), dtype=tl.int32)
    for start in range(0, n_cols, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_cols
        v = tl.load(base + offs, mask=mask, other=0.0)
        acc += tl.sum((v != 0).to(tl.int32), axis=0)
    res = (acc > 0).to(tl.float32)
    tl.store(Out + row, res)


@triton.jit
def _gelu_bias_kernel(X, B, Out, n_out, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_out
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + tl.arange(0, 1), mask=tl.arange(0, 1) < 1, other=0.0).to(tl.float32)
    v = x + b
    out = 0.5 * v * (1.0 + tl.erf(v * 0.7071067811865476))
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        batch = x.shape[0]
        n_cols = x.shape[1]
        any_out = torch.empty((batch, 1), device=x.device, dtype=x.dtype)
        _row_any_kernel[(batch,)](x, any_out, n_cols, BLOCK=1024)
        out = torch.empty((batch, 1), device=x.device, dtype=x.dtype)
        _gelu_bias_kernel[(triton.cdiv(batch * 1, 128),)](
            any_out, self.bias, out, batch * 1, BLOCK=128
        )
        return out
