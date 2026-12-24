import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Reference operator:
#     x = nn.SiLU()(x)            # x * sigmoid(x)
#     x = torch.isneginf(x)       # bool tensor: (x == -inf)
#     return x
#
# Canonical CANN-fused SiLU(x) = x * sigmoid(x) = x * (1.0 + exp(-x)) ** -1
#   (one mul + one sigmoid/exp; no divide-by-(1+sig) rounding difference).
#
# This Triton build exposes tl.isfinite but not tl.isneginf/tl.isinf.
# Define  isneginf(v) := isfinite(x) & (v == -inf).
# For every finite x (incl. +-1e38 -> -0.0, and the -10000 guard path) the
# finite-SiLU value is finite so the equality is False and isfinite(x)=True,
# giving False exactly like torch.isneginf(SiLU(x)).  For -inf input the
# canonical float64 result is False and isfinite(x)=False forces False, so no
# CANN-unknown inf-divide path is ever reached.
# ----------------------------------------------------------------------------


def _cdiv(a, b):
    return (a + b - 1) // b


@triton.jit
def _silu_isneginf_1d(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(X + offs, mask=m)
    neg = (x == float("-inf"))
    xf = tl.where(neg, -10000.0, x)          # guard -inf for sigmoid/exp
    v = xf * tl.sigmoid(xf)                  # SiLU(x)
    b = tl.isfinite(xf) & (v == float("-inf"))
    tl.store(OUT + offs, b, mask=m)


@triton.jit
def _silu_isneginf_2d(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(X + offs, mask=m)
    neg = (x == float("-inf"))
    xf = tl.where(neg, -10000.0, x)
    v = xf * tl.sigmoid(xf)
    b = tl.isfinite(xf) & (v == float("-inf"))
    tl.store(OUT + offs, b, mask=m)


def _silu_isneginf(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x, dtype=torch.bool)
    N = x.numel()
    BLOCK = 256
    grid = (_cdiv(N, BLOCK),)
    _silu_isneginf_1d[grid](x, out, N, BLOCK_SIZE=BLOCK)
    return out


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _silu_isneginf(x)
