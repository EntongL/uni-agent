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
# Canonical CANN-fused form of SiLU(x) = x * sigmoid(x):
#     x * (1.0 + exp(-x)) ** -1
# (one mul + one sigmoid / exp; no divide-by-(1+sig) rounding difference).
#
# Elementwise boolean predicate; result dtype bool, shape broadcast of input.
# ----------------------------------------------------------------------------


def _cdiv(a, b):
    return (a + b - 1) // b


@triton.jit
def _silu_isneginf_1d(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(X + offs, mask=m)
    x = tl.where(tl.isinf(x) & (x < 0), -10000.0, x)  # guard -inf for sigmoid
    s = tl.sigmoid(x)                                  # x*sigmoid(x) == SiLU(x)
    v = x * s
    b = tl.isneginf(v)
    b = tl.where(tl.isinf(x) & (x < 0), False, b)      # canonical -inf => False
    tl.store(OUT + offs, b, mask=m)


@triton.jit
def _silu_isneginf_2d(X, OUT, n_outer, stride_m, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    m = offs < n_outer
    ptrs = X + offs[:, None] * stride_m + tl.arange(0, BLOCK_N)[None, :]
    x = tl.load(ptrs, mask=m[:, None], other=0.0)
    x = tl.where(tl.isinf(x) & (x < 0), -10000.0, x)
    s = tl.sigmoid(x)
    v = x * s
    b = tl.isneginf(v)
    b = tl.where(tl.isinf(x) & (x < 0), False, b)
    tl.store(OUT + offs[:, None] * stride_m + tl.arange(0, BLOCK_N)[None, :],
             b, mask=m[:, None])


def _silu_isneginf(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x, dtype=torch.bool)
    dev = x.device
    if x.dim() == 0:
        xb = x.reshape(1)
        _silu_isneginf_1d[(1,)](xb, out.reshape(1), 1, BLOCK_SIZE=1)
        return out
    if x.dim() == 1:
        N = x.numel()
        BLOCK = 256
        grid = (_cdiv(N, BLOCK),)
        _silu_isneginf_1d[grid](x, out, N, BLOCK_SIZE=BLOCK)
        return out
    x2 = x.reshape(-1, x.shape[-1])
    M, K = x2.shape
    stride_m = K
    BLOCK_N = 128
    BLOCK_M = 16
    if K >= BLOCK_N:
        grid = (M, _cdiv(K, BLOCK_N))
        _silu_isneginf_2d[grid](x2, out, K, stride_m, BLOCK_N=BLOCK_N)
    else:
        grid = (_cdiv(M, BLOCK_M), K)
        _silu_isneginf_2d[grid](x2, out, M, stride_m, BLOCK_N=BLOCK_N)
    return out


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _silu_isneginf(x)
