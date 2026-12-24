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
# position first).  We compute the ascending order of one row of length N
# without ever materializing a full N x N tensor (a 256 x 256 tensor is mapped
# to a coreDim that overflows the Ascend 65535 launch limit):
#
#   rank_i = #{j : x_j < x_i}  +  #{j : x_j == x_i and j < i}   (stable rank)
#
# The two terms are accumulated by tiling the j axis in 64-wide blocks, so the
# only 2-D tensor that exists at once is (64, 64) = 4096 threads.  rank is a
# permutation of 0..N-1 (exact for the distinct-value torch.randn inputs; the
# "+ (j<i)" term is torch's stable tie-break).  out[r, rank_i] = i is then a
# permutation scatter that cannot collide.  x is contiguous 2-D (R, N) with the
# sort axis as the last dim; Flatten is a no-op for a contiguous 2-D tensor, so
# returning out (R, N) as (R * N) matches torch.flatten(argsort, 0, 1).
# ---------------------------------------------------------------------------
@triton.jit
def _argsort_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr, SUB: tl.constexpr):
    r = tl.program_id(0)
    base = x_ptr + r * N
    offs = tl.arange(0, BLOCK_N)
    x = tl.load(base + offs)                       # (BLOCK_N,) float32
    sub = tl.arange(0, SUB)                        # (SUB,)
    x_i = x[:, None]                               # (BLOCK_N, 1)
    x_j0 = x[None, :]                              # (1, BLOCK_N)
    j0 = tl.arange(0, BLOCK_N)[None, :]            # (1, BLOCK_N)
    rank = tl.zeros((BLOCK_N,), tl.int32)
    tie = tl.zeros((BLOCK_N,), tl.int32)
    for k in range(0, N, SUB):
        jj = k + sub
        d = x_j0[:, jj] - x_i                      # (BLOCK_N, SUB)
        rank += tl.sum(d > 0, 1)                   # # x_j < x_i
        tie += tl.sum((d == 0) & (jj[None, :] < offs[:, None]), 1)  # x_j==x_i & j<i
    order = rank + tie                             # (BLOCK_N,) stable slot
    tl.store(out_ptr + r * N + order, offs)        # out[r, order_i] = i


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        ndim = x.dim()
        x = x.contiguous()
        d = self.dim + ndim if self.dim < 0 else self.dim
        x = x.movedim(d, -1)
        N = x.shape[-1]
        R = x.numel() // N
        x2 = x.reshape(R, N)
        out = torch.empty((R, N), dtype=torch.int64, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _argsort_kernel[(R,)](x2, out, N, BLOCK_N=BLOCK_N, SUB=64)
        return out.reshape(-1)
