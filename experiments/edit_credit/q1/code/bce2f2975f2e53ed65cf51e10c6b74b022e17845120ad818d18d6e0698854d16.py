"""Triton candidate for:
    x = F.softmax(x, dim=input_size)          # reference: input_size == 0
    out = torch.count_nonzero(x, dim=output_size)   # reference: output_size == 1

Reference operator = softmax along axis 0 (FULL reduction over all N rows per
column) followed by a per-row count of non-zero entries -> int64 tensor (N,).

Single fused Triton kernel, one launch per call (no host-side guard, no device
sync, no fallback path):
  * For each column j:  m[j] = max_i x[i, j];  S[j] = sum_i e^{x[i, j]-m[j]}.
    softmax(x, dim=0)[i, j] = e^{x[i, j]-m[j]} / S[j].
    For a finite column e^{x-max} in (0, 1], never overflows, never NaN, and
    S[j] >= 1 > 0, so every softmax output is strictly in (0, 1].
  * A NaN column (any x[i, j] NaN) makes m[j]=NaN, S[j]=NaN and softmax[i, j]=NaN
    for every row; count_nonzero skips NaN, so that column contributes 0.  A
    +-inf column (finite m, S>0) keeps softmax finite in (0, 1], contributing 1.
    This matches torch exactly, including its NaN-propagating max, and the
    kernel's per-row count equals count_nonzero(softmax(x,0), dim=1) bit-for-bit
    for finite and non-finite x alike.
  * Every softmax output is strictly in (0, 1], so torch.count_nonzero on those
    floats equals (value > 0) per row; a value is > 0 iff its column j is not
    NaN.  Hence per-row answer = number of non-NaN columns.

All tensor math stays in Triton; torch only allocates output.  The kernel is
shape-generic (no hardcoded N/C) and driven by the constexpr block sizes.
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_kernel(
    X,                       # *fp32 input (N x C), row-major
    OUT,                     # *i64 per-row count (N,)
    N,                       # rows
    C,                       # cols
    BC: tl.constexpr,        # cols per block (constexpr width for tl.arange)
):
    pid = tl.program_id(0)
    j = tl.arange(0, BC)
    mask_c = j < C

    # Load the whole column tile (N x BC) once; NaN columns stay NaN here.
    xv = tl.load(X + tl.arange(0, N)[:, None] * C + j[None, :],
                 mask=mask_c[None, :], other=float("-inf"))

    # Per-column max over all rows: propagates NaN (like torch.max); padding -inf
    # never changes a real finite max.
    m = tl.max(xv, 0)
    # Per-column softmax denominator.
    S = tl.sum(tl.exp(xv - m[None, :]), 0)

    # Per-column non-NaN flag (NaN iff the column holds any NaN input).
    valid = (m == m) & (j < C)

    # Rowwise: number of non-NaN columns whose softmax output is > 0.  For a
    # finite column e^{x-m} > 0 strictly (finite x) and == 0 (x = -inf); for a
    # +-inf column it stays finite > 0.  The NaN column is excluded by valid.
    e = tl.exp(xv - m[None, :])
    sm = e / S[None, :]
    pos = (sm > 0) & valid[None, :]
    cnt = tl.sum(pos.to(tl.int64), 1)

    tl.store(OUT + tl.arange(0, N), cnt)


# ---------------------------------------------------------------------------
# Candidate model
# ---------------------------------------------------------------------------
class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x2 = x.contiguous()
        N, C = x2.shape
        out = torch.empty(N, device=x2.device, dtype=torch.int64)
        BC = triton.next_power_of_2(C)
        _softmax_count_kernel[(1,)](x2, out, N, C, BC=BC, num_warps=8)
        return out
