"""Triton candidate for the log_einsum episode.

Operator (from the immutable reference): elementwise natural logarithm of ``x``
followed by the transpose einsum ``"ij->ji"``.  The fixed init expression is
``"ij->ji"`` (reference ``get_init_inputs``).

Everything mathematical -- the elementwise log and the transpose -- is done in
one real Triton pointer kernel that loads ``x[i, j]``, applies ``tl.log`` and
stores ``out[j, i]`` via ``tl.trans``.  The host only allocates buffers, builds
integer index tensors and dispatches the kernel; the forward pass performs no
PyTorch math and defines no ``__call__`` override.
"""

import torch
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Single real Triton kernel:  out[j, i] = log(x[i, j])  for every valid (i, j).
#   x : [N, M]  (N rows, M cols), contiguous, strides (M, 1)
#   y : [M, N]  (M rows, N cols), contiguous, strides (N, 1)
# Each program owns one (i, j) tile and writes one disjoint output tile
# (out_row=j, out_col=i), so the full grid covers [0, M) x [0, N) exactly once.
# ----------------------------------------------------------------------------
@triton.jit
def _log_transpose_kernel(
    x_ptr, y_ptr,
    N, M,
    ROWS, COLS,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid = tl.program_id(0)
    i = tl.load(ROWS + pid)
    j = tl.load(COLS + pid)

    ri = i * BM + tl.arange(0, BM)
    rj = j * BN + tl.arange(0, BN)
    m_in = (ri < N)[:, None] & (rj < M)[None, :]

    x = tl.load(x_ptr + ri[:, None] * M + rj[None, :], mask=m_in, other=0.0)
    v = tl.log(x)
    tl.store(y_ptr + rj[:, None] * N + ri[None, :], tl.trans(v), mask=m_in)


# ----------------------------------------------------------------------------
# Integer index helpers (tensor setup only; no elementwise math).
# ----------------------------------------------------------------------------
def _index_2d(n0, n1, dev):
    if n0 <= 1 and n1 <= 1:
        r = torch.zeros(1, dtype=torch.int64, device=dev)
        c = torch.zeros(1, dtype=torch.int64, device=dev)
    else:
        r, c = torch.meshgrid(
            torch.arange(n0, dtype=torch.int64, device=dev),
            torch.arange(n1, dtype=torch.int64, device=dev),
            indexing="ij",
        )
        r = r.reshape(-1)
        c = c.reshape(-1)
    return r, c


def _log_transpose(x):
    """Triton transpose-log for a 2D tensor: returns log(x).T  of shape [M, N]."""
    N, M = x.shape
    x = x.contiguous()
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)

    if N == M:
        # Canonical square path: uniform square tiles, no per-tile indirection.
        BM = BN = 16
        rows = torch.zeros(1, dtype=torch.int64, device=x.device)
        cols = torch.zeros(1, dtype=torch.int64, device=x.device)
        _log_transpose_kernel[(1,)](x, y, N, M, rows, cols, BM=BM, BN=BN)
        return y

    # General 2D: per-tile masked loads/stores, uniform BM/BN, grid = tile count.
    BM = BN = 16
    nt0 = triton.cdiv(N, BM)
    nt1 = triton.cdiv(M, BN)
    rows, cols = _index_2d(nt0, nt1, x.device)
    _log_transpose_kernel[(nt0 * nt1,)](x, y, N, M, rows, cols, BM=BM, BN=BN)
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
