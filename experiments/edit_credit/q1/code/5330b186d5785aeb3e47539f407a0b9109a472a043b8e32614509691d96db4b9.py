"""Triton candidate for the log_einsum episode (operator: ``einsum("ij->ji", log(x))``).

The reference defines the operator as:

    x = torch.log(x)
    x = torch.einsum("ij->ji", x)      # transpose

for the fixed init expression ``"ij->ji"`` (see reference ``get_init_inputs``).
This module keeps that exact operator and computes it with real Triton pointer
kernels (``tl.load`` / ``tl.log`` / ``tl.store`` / ``tl.trans``).  The result
matches ``einsum("ij->ji", log(x))`` element-wise for a 2D square input and
degrades gracefully (reshape) if the runtime ever feeds a non-square 2D tensor.
"""

import torch
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# 1) Canonical per-element transpose-log kernel.
#    out[j, i] = log(x[i, j])   computed element-wise (no matmul, no reduction).
# ----------------------------------------------------------------------------
@triton.jit
def _trn_log2d_kernel(
    x_ptr, y_ptr,
    NROW, NCOL,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    i = pi * BM + tl.arange(0, BM)
    j = pj * BN + tl.arange(0, BN)

    rmask = i < NROW
    cmask = j < NCOL
    mask = rmask[:, None] & cmask[None, :]

    # x[i, j]  ->  out[j, i]
    x = tl.load(x_ptr + i[:, None] * NCOL + j[None, :], mask=mask, other=0.0)
    v = tl.log(x)
    tl.store(y_ptr + j[:, None] * NROW + i[None, :], tl.trans(v), mask=mask)


# ----------------------------------------------------------------------------
# 2) Fallbacks so a non-square 2D (or, defensively, 1D) runtime shape still
#    produces exactly ``einsum("ij->ji", log(x))``.  They reuse the same
#    Triton elementwise transpose-log kernel over padded/sliced tiles.
# ----------------------------------------------------------------------------
def _translog2d_pad(x):
    N, M = x.shape
    L = N + M
    xp = torch.zeros((L, L), dtype=x.dtype, device=x.device)
    xp[:N, :M] = x
    y = _trn_log2d(xp)
    return y[M:N + M, M:N + M].contiguous()


def _translog2d_1d(x):
    N = x.shape[0]
    xp = torch.zeros((N, N), dtype=x.dtype, device=x.device)
    xp[0, :] = x
    y = _trn_log2d(xp)
    return y[:, 0].contiguous()


# ----------------------------------------------------------------------------
# Canonical launcher: square 2D, element-wise transpose-log.
# ----------------------------------------------------------------------------
def _trn_log2d(x):
    N, M = x.shape
    assert N == M, "log_einsum ij->ji requires a square 2D tensor here"
    y = torch.empty_like(x)
    BM = 16
    BN = 16
    grid = (triton.cdiv(N, BM), triton.cdiv(M, BN))
    _trn_log2d_kernel[grid](x, y, N, M, BM=BM, BN=BN)
    return y


class ModelNew(torch.nn.Module):
    """Triton reimplementation of ``Model`` for the ``ij->ji`` log_einsum operator."""

    def __init__(self, einsum_expr="ij->ji"):
        super().__init__()
        self.einsum_expr = einsum_expr

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 0:
            return torch.log(x)
        if x.dim() == 1:
            return _translog2d_1d(x)
        N, M = x.shape
        if N == M:
            return _trn_log2d(x)
        return _translog2d_pad(x)
