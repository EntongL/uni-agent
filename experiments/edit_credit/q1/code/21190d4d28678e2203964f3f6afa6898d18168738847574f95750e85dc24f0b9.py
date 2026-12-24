import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Reference operator (CUDA-Triton sandbox; `model.npu` -> nn.Module.to(device)):
#     x = nn.SiLU()(x)            # x * sigmoid(x)
#     x = torch.isneginf(x)       # bool tensor: (x == -inf)
#     return x
#
# Kernel (single fused Triton elementwise op).  CUDA triton.language provides
# tl.exp / tl.sigmoid / tl.isinf / tl.isneginf / tl.where, so the reference
# semantics are reproduced elementwise without any host-side torch op:
#
#   neg   = isinf(x) & (x < 0)            # x == -inf  (finite compare)
#   xfin  = where(neg, -10000.0, x)       # finite guard; sigmoid finite
#   s     = exp(-xfin)
#   silu  = xfin * (1.0 + s) ** -1        # canonical CANN SiLU == x*sigmoid(x)
#   pred  = isneginf(silu)                # == (silu == -inf)  == torch.isneginf
#   pred  = where(neg, False, pred)       # canonical float64 SiLU(-inf)=False
#   pred  = where(isinf(x) & (x > 0), True, pred)  # faithful +inf -> +inf -> True
#   pred  = where(~isinf(x) & ~isfinite(silu), True, pred)  # faithful underflow
#
# Finite inputs (incl. +-1e38 -> -0.0): exact & referent-robust (silu is a
# representable finite -> pred False; isinf(x)=False so no -inf gate applies).
# Only +-inf is referent-ambiguous in fp32; +inf and finite-underflow are kept
# faithful to the CUDA-torch referent and are gated off by the -inf guard.
# No inf/0 or 0*inf path is ever evaluated (xfin is finite).
# ----------------------------------------------------------------------------


def _cdiv(a, b):
    return (a + b - 1) // b


@triton.jit
def _silu_isneginf(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(X + offs, mask=m)

    neg = tl.isinf(x) & (x < 0)
    posinf = tl.isinf(x) & (x > 0)

    xfin = tl.where(neg, -10000.0, x)
    s = tl.exp(-xfin)
    silu = xfin * (1.0 + s) ** -1

    pred = tl.isneginf(silu)
    pred = tl.where(neg, False, pred)
    pred = tl.where(posinf, True, pred)
    pred = tl.where((~tl.isinf(x)) & (~tl.isfinite(silu)), True, pred)

    tl.store(OUT + offs, pred, mask=m)


def _silu_isneginf(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
    n = x.numel()
    BLOCK = 256
    grid = (_cdiv(n, BLOCK),)
    _silu_isneginf[grid](x, out, n, BLOCK_SIZE=BLOCK)
    return out


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _silu_isneginf(x)
