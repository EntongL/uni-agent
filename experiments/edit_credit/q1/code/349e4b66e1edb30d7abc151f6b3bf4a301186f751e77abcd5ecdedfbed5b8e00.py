import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator = torch.sort(torch.repeat_interleave(x, R, dim=d), dim=d, stable=True)
#
# repeat_interleave turns each line element x[b][j] into R consecutive copies.
# Sorting the line yields a concatenation of R blocks; block k holds the k-th
# order statistic of every element of the line.  Ordering elements by the pair
# (value, source_index) lexicographically (== torch.sort stable=True) gives a
# unique, well-defined order.  tl.sort sorts a 2-D vector of pairs
# lexicographically (first column then second), so sorting the matrix
# M[n][r] = (x[b][n], r) column-wise puts, in column r, the value of the r-th
# smallest element of the line.  Block k = column k*N + j.
#
# For each output slot i we derive its global order rank r = k*N + j, and
# recover the r-th smallest value with an exact float search (<= then count).
# ---------------------------------------------------------------------------
@triton.jit
def _sortline_kernel(x_ptr, out_ptr,
                     N, R, NRB,
                     BN: tl.constexpr, BR: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_j = tl.program_id(1)

    # per-element pairs (value, index) : identical value across N rows,
    # distinct index across rows -> unique lexicographic order.
    vcol = tl.load(x_ptr + pid_b * N + tl.arange(0, BN)).to(tl.float32)
    vcol = tl.where(tl.arange(0, BN) < N, vcol, 0.0)   # zero pad
    val_r = tl.broadcast_to(vcol[:, None], (BN, BR))
    idx_r = tl.broadcast_to(tl.arange(0, BN)[:, None], (BN, BR)).to(tl.float32)
    pairs_r = tl.join(val_r, idx_r)                    # [BN, BR, 2]

    spairs = tl.sort(pairs_r, 0)                       # [BN, BR, 2] lexicographic
    spairs = tl.where(tl.arange(0, BN)[:, None] < N, spairs, 0.0)
    vsorted = spairs[:, 0, 0]                          # [BN, BR] col r = r-th smallest

    kk = pid_j // BR
    r = pid_j % BR
    rank_k = kk * N
    g2 = rank_k + tl.arange(0, BN)
    m2 = (g2 >= rank_k) & (g2 < rank_k + N)

    vrow = vsorted[:, r].to(tl.float32)                # [BN] candidates (row order)
    lt = tl.sum(tl.where(m2[:, None], tl.where(vsorted[:, None] < vrow[:, None], 1, 0), 0), 1)
    le = tl.sum(tl.where(m2[:, None], tl.where(vsorted[:, None] <= vrow[:, None], 1, 0), 0), 1)
    eq = tl.where((lt < r) & (le >= r), 1, 0)          # exact r-th smallest value
    val = tl.sum(eq[:, None] * vrow[:, None], 0)

    tl.store(out_ptr + pid_b * NRB + kk * N + pid_j, val.to(x_ptr.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = int(repeat_interleave_repeats)
        self.sort_dim = int(sort_dim)
        self.sort_stable = bool(sort_stable)

    def forward(self, x):
        x = x.contiguous()
        R = self.repeat_interleave_repeats
        d = self.sort_dim
        shape = list(x.shape)
        N = shape[d]
        B = int(x.numel() // N)
        NRB = N * R

        BR = triton.next_power_of_2(R)
        BN = triton.next_power_of_2(N)

        out = x.new_empty((B, R, N))

        _sortline_kernel[(B, N)](x, out, N, R, NRB, BN=BN, BR=BR)

        return out.reshape(shape[:d] + [NRB] + shape[d + 1:])


def get_inputs():
    return [torch.randn(1, 3, 4, 7)]


def get_init_inputs():
    return [2, 1, True]
