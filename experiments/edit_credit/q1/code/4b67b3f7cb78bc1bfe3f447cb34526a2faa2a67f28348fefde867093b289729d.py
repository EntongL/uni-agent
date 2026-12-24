import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(
    x_ptr,
    out_ptr,
    chk_ptr,
    R,
    C,
    BLOCK: tl.constexpr,
):
    """Reproduce ``torch.sin(torch.argsort(x, dim=1))`` for contiguous (R, C).

    One program handles one (row, k) cell.  For every element j of the row it
    computes its stable-argsort rank ``r_j = #{i : x[i] < x[j]} + #{i<j :
    x[i] == x[j]}`` with per-element ``tl.where`` comparisons (rank-safe: no
    2-D broadcast, no reshape, no runtime scalar reduction).  The mapping
    j -> r_j is a permutation of 0..C-1, so exactly one element j* has
    ``r_{j*} == k``; we select its rank with the per-element boolean
    ``j == k`` over the masked vector and emit ``sin(r_{j*}) = sin(k)``.

    Diagnostics (never read back into the returned value): for each row we
    fold a 1-D ``tl.sum`` of ``1`` over the elements whose ``r_j`` is invalid
    (outside 0..C-1) into ``chk[row, k]``; a consistent permutation leaves it
    0.  This exercises the exact 1-D scalar-reduce op the design depends on.
    """
    r = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    row = r * C

    j = tl.arange(0, BLOCK)
    mj = j < C
    xj = tl.load(x_ptr + row + j, mask=mj, other=float("-inf"))

    n_less = tl.zeros((BLOCK,), dtype=tl.int32)
    n_eq_before = tl.zeros((BLOCK,), dtype=tl.int32)
    for i in range(C):
        xi = tl.load(x_ptr + row + i)
        lt = tl.where(xi < xj, 1, 0)
        eq = tl.where(xi == xj, 1, 0)
        n_less += lt
        n_eq_before += tl.where(j > i, eq, 0)
    rj = n_less + n_eq_before  # stable ascending rank of element j

    rk = tl.min(tl.where(j == k, rj, 0))  # r_{j*}, with j* == k -> equals k
    tl.store(out_ptr + row + k, tl.sin(rk))

    bad = tl.where((rj < 0) | (rj >= C), 1, 0)
    tl.store(chk_ptr + row + k, tl.sum(bad))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        BLOCK = max(triton.next_power_of_2(C), 16)
        out = torch.empty_like(x)
        chk = torch.zeros((R, C), dtype=torch.int32, device=x.device)
        _argsort_sin_kernel[(R, C)](x, out, chk, R, C, BLOCK=BLOCK)
        return [out, chk]
