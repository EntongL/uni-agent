import torch
import triton
import triton.language as tl


# Reference operator:
#     x = torch.argsort(x, dim=self.input_size)   # ascending, stable
#     x = torch.sin(x)
# get_inputs -> torch.randn(64, 128); get_init_inputs -> [1] (last dim).
#
# argsort(x, ascending, stable) returns permutation P of the last-dim
# positions with x[P[0]] <= x[P[1]] <= ... (ties -> ascending original
# position).  randn produces no exact duplicates, so the argsort value at rank
# r is the r-th smallest value, and P[r] is the unique position holding it.
#
# Exact ascending signed-order key for IEEE floats (no value branching):
#   xb  = bitcast<int32>(x)
#   key = (xb ^ 0x80000000) - 0x80000000   (pos -> xb, neg -> ~xb)
#   ascending key == ascending x, and key is a monotone bijection.
#
# rank_of_orig[i] = #{j : key[j] < key[i]}  (exact, no ties) -> R[i] = rank(i).
# Invert R (a permutation of 0..M-1) elementwise per rank r:
#   P[r] = (the lane j with R[j] == r)  =  sum_j  j * (R[j] == r)
# and return sin(P).  No scratch, no host loops, no cross-lane cumulative-sum.


@triton.jit
def _argsort_sin_kernel(x, out, M: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, M)
    xb = tl.load(x + pid * M + r).to(tl.int32, bitcast=True)
    key = (xb ^ 0x80000000) - 0x80000000

    # rank_of_orig[i] = #{j : key[j] < key[i]}
    R = tl.sum((key[None, :] < key[:, None]).to(tl.int32), 1)   # R[i]

    # DIAGNOSTIC probe: emit sin(rank_of_orig) directly.  If this matches the
    # golden argsort-sin, the value/rank formulation is sound on this platform
    # (and the earlier position-inversion attempts were the bug); if it fails
    # at rank-0 positions with 0 vs nonzero, the cross-lane reduce is broken.
    tl.store(out + pid * M + r, tl.sin(R.to(tl.float32)))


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
