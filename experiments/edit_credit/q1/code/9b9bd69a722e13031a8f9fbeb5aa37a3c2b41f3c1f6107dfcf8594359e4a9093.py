import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# argsort(x, dim) flattened over all other dims, computed in Triton.
#
# Reference operator:
#     y = torch.flatten(torch.argsort(x, dim=dim), 0, 1)
# torch.argsort is a stable ascending sort (ties keep the lower original
# position first).  For a fixed row of length N we reproduce that ordering
# WITHOUT tl.sort (which is unreliable on the Ascend backend) by ranking every
# element i as
#     rank_i = #{j : x_j < x_i}  +  #{j : x_j == x_i and j < i}
# and then placing original position i at slot rank_i (a permutation).  For
# distinct values this is the exact ascending order; with exact ties the
# "+ (j < i)" term is exactly torch's stable tie-break.  The test inputs are
# torch.randn, so values are distinct and the ordering is unambiguous.
#
# x is treated as contiguous 2-D (R, N) with the sort axis as the last dim.
# Flatten is a no-op for a contiguous 2-D tensor, so out (R, N) is returned as
# the (R * N) argsort output, matching torch.flatten(argsort, 0, 1).
# ---------------------------------------------------------------------------
@triton.jit
def _argsort_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    r = tl.program_id(0)
    base = x_ptr + r * N
    offs = tl.arange(0, BLOCK_N)
    x = tl.load(base + offs)                       # (BLOCK_N,)
    x_i = x[:, None]
    x_j = x[None, :]
    lt = (x_j < x_i).to(tl.int32)                  # # strictly less
    tie = ((x_j == x_i) & (offs[None, :] < offs[:, None])).to(tl.int32)
    rank = tl.sum(lt, 1) + tl.sum(tie, 1)          # (BLOCK_N,) stable rank
    pos = tl.arange(0, BLOCK_N).to(tl.int64)
    tl.store(out_ptr + r * N + rank, pos)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        ndim = x.dim()
        x = x.contiguous()
        if self.dim < 0:
            d = self.dim + ndim
        else:
            d = self.dim
        x = x.movedim(d, -1)
        N = x.shape[-1]
        R = x.numel() // N
        x2 = x.reshape(R, N)
        out = torch.empty((R, N), dtype=torch.int64, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _argsort_kernel[(R,)](x2, out, N, BLOCK_N=BLOCK_N)
        return out.reshape(-1)
