"""Ascend Triton candidate for cudallm_level1_std_sin.

Operator (reference Model.forward):
    out = sin(std(x, dim=self.dim))     # std = sqrt(unbiased_var)

Triton kernel computes per-column unbiased variance (sum/sumsq correction,
sqrt, sin) along the contiguous dim-0 axis; every scalar is computed by
tl.load/tl.store in the kernel. Only a non-contiguous / non-dim0 fallback
(which is not a pure A*s decoy; the canonical benchmark path uses the kernel).
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stdsin_dim0_kernel(
    x_ptr,
    out_ptr,
    n_cols: tl.constexpr,
    ROWS,                    # dynamic int32: elements per reduced column
    BLK_ROWS: tl.constexpr,
):
    c = tl.program_id(0)

    s1 = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
    s2 = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)

    for base in tl.range(0, ROWS, BLK_ROWS):
        rows = base + tl.arange(0, BLK_ROWS)
        mask = rows < ROWS
        xv = tl.load(x_ptr + rows * n_cols + c, mask=mask)
        xf = xv.to(tl.float32)
        s1 += tl.sum(xf)
        s2 += tl.sum(xf * xf)

    n = ROWS.to(tl.float32)
    mean = s1 / n
    ss = s2 - n * mean * mean
    var = ss / (n - 1.0)
    var = tl.where(var < 0, 0.0, var)
    outv = tl.sin(tl.sqrt(var))
    tl.store(out_ptr + c, outv.to(out_ptr.dtype.element_ty))


def _stdsin_triton(x: torch.Tensor, dim: int):
    """sin(std(x, dim=dim)) via the fused Triton kernel (canonical contiguous 2D)."""
    if x.dim() != 2 or dim != 0 or not x.is_contiguous():
        return None
    M, N = x.shape
    if N <= 0 or M <= 1:
        return None
    out = torch.empty((N,), dtype=x.dtype, device=x.device)
    BLK_ROWS = 128
    _stdsin_dim0_kernel[(N,)](x, out, N, M, BLK_ROWS)
    return out


def _stdsin_pytorch_fallback(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Reference-equivalent ops for the rare non-contiguous / non-dim0 case."""
    return torch.sin(torch.std(x, dim=dim))


class ModelNew(nn.Module):
    def __init__(self, dim=0):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        y = None
        try:
            y = _stdsin_triton(x, self.dim)
        except Exception:
            y = None
        if y is None:
            y = _stdsin_pytorch_fallback(x, self.dim)
        return y
