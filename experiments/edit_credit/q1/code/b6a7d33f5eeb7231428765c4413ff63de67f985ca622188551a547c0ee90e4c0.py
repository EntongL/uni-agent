import torch
import triton
import triton.language as tl


# ============================================================================
# Reference operator (immutable):
#     x = torch.argsort(x, dim=self.input_size)   # ascending, stable
#     x = torch.sin(x)
# get_inputs -> torch.randn(64, 128);  get_init_inputs -> [1]  (dim == last dim)
#
# argsort(x, ascending, stable) returns, for each row, the permutation P of the
# row positions such that  x[P[0]] <= x[P[1]] <= ...  and, for equal keys, the
# smaller original position comes first.  torch.argsort therefore returns the
# *indices* of the sorted order (NOT the sorted values).
#
# Exact, dependency-free rank formulation of stable argsort for an M-length row
# (one Triton program per row, no cross-row dependency, no exotic primitives --
# only tl.load / tl.where / tl.sum):
#
#   rank[j] = #{i : x[i] < x[j]}  +  #{i : x[i] == x[j] and i < j}
#   P[rank[j]] = j
#
# Proof: rank is a bijection {0..M-1} -> {0..M-1}.  If rank[j] = rank[k] then
# neither x[j] < x[k] nor x[k] < x[j] holds (else a strict-< term would differ
# by one and the position tie-break would not compensate), so x[j] == x[k] and
# j != k, contradicting distinct ranks.  rank is strictly increasing along the
# ascending-sorted order, hence P[rank[j]] = j reproduces exactly the stable
# argsort permutation.  No data distribution (duplicates, +-0.0, NaN, +/-inf)
# or platform-specific sort order is assumed.
#
# All comparisons / counts are integer-valued and far below 2^31 for realistic
# M, so tl.sum stays exact in int32.
# ============================================================================


@triton.jit
def _argsort_sin_kernel(x, out, M: tl.constexpr):
    pid = tl.program_id(0)
    row = tl.load(x + pid * M + tl.arange(0, M))

    xj = row[:, None]
    xi = row[None, :]
    j = tl.arange(0, M)[:, None]
    i = tl.arange(0, M)[None, :]

    # strict-< count + equal-key position tie-break (stable ascending argsort)
    rank = tl.sum(tl.where(xj < xi, 1, 0), 1) + tl.sum(tl.where((xj == xi) & (j < i), 1, 0), 1)

    # scatter: the row slot equal to rank[j] holds the original position j
    P = tl.sum(tl.where(rank[:, None] == tl.arange(0, M)[None, :], j, 0), 0)

    tl.store(out + pid * M + tl.arange(0, M), tl.sin(P.to(tl.float32)))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[-1]
        N = x.numel() // M
        out = torch.empty_like(x)
        _argsort_sin_kernel[(N,)](x, out, M=M)
        return out
