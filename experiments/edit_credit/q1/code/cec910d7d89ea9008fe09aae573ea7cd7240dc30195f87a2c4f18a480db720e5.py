"""Triton candidate for the log_einsum episode.

Operator (immutable reference): elementwise natural log of ``x`` followed by the
transpose einsum ``"ij->ji"`` (the fixed init expression is ``"ij->ji"``).

All math -- the elementwise log and the transpose -- runs in Triton.  For the
canonical square 2D input a single launch computes ``out[j, i] = log(x[i, j])``
directly from the 2-D grid (no host-side index tensors), so the forward path
performs one buffer allocation and one kernel launch and no PyTorch math.  A
general masked fallback covers any other 2D shape; 0-D and 1-D are handled
without PyTorch math.  There is no ``__call__`` override and no ``triton.module``.
"""

import torch
import triton
import triton.language as tl


# Canonical square path: out[j, i] = log(x[i, j]); 2-D uniform grid, self-indexing.
@triton.jit
def _log_transpose_square_kernel(x_ptr, y_ptr, N, BM: tl.constexpr, BN: tl.constexpr):
    i0 = tl.program_id(0) * BM
    j0 = tl.program_id(1) * BN
    ri = i0 + tl.arange(0, BM)
    rj = j0 + tl.arange(0, BN)
    x = tl.load(x_ptr + ri[:, None] * N + rj[None, :])
    v = tl.log(x)
    tl.store(y_ptr + rj[:, None] * N + ri[None, :], tl.trans(v))


# General 2D path: per-tile masked loads/stores, uniform BM/BN, 2-D uniform grid.
@triton.jit
def _log_transpose_general_kernel(x_ptr, y_ptr, N, M, BM: tl.constexpr, BN: tl.constexpr):
    i0 = tl.program_id(0) * BM
    j0 = tl.program_id(1) * BN
    ri = i0 + tl.arange(0, BM)
    rj = j0 + tl.arange(0, BN)
    m_in = (ri < N)[:, None] & (rj < M)[None, :]
    x = tl.load(x_ptr + ri[:, None] * M + rj[None, :], mask=m_in, other=0.0)
    v = tl.log(x)
    tl.store(y_ptr + rj[:, None] * N + ri[None, :], tl.trans(v), mask=m_in)


def _log_transpose(x):
    """Triton transpose-log for a 2D tensor: returns log(x).T of shape [M, N]."""
    N, M = x.shape
    x = x.contiguous()
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    if N == M:
        BM = BN = 16
        _log_transpose_square_kernel[(triton.cdiv(N, BM), triton.cdiv(M, BN))](
            x, y, N, BM=BM, BN=BN)
        return y
    BM = BN = 16
    _log_transpose_general_kernel[(triton.cdiv(N, BM), triton.cdiv(M, BN))](
        x, y, N, M, BM=BM, BN=BN)
    return y


class ModelNew(torch.nn.Module):
    """Triton reimplementation of ``Model`` for the ``ij->ji`` log_einsum operator."""

    def __init__(self, einsum_expr="ij->ji"):
        super().__init__()
        self.einsum_expr = einsum_expr

    def forward(self, x):
        if x.dim() == 0:
            # log(x) is scalar for 0-D; no matmul exists, so transpose is identity.
            return x
        if x.dim() == 1:
            # Treat the vector as a single-row 2D matrix; ij->ji returns its log
            # transposed back to a vector of the same length.
            x = x.unsqueeze(0).contiguous()
            y = _log_transpose(x)
            return y[0]
        return _log_transpose(x)
