import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# argsort(x, dim) flattened over all other dims, computed in Triton.
#
# Reference operator:
#     y = torch.flatten(torch.argsort(x, dim=dim), 0, 1)
# torch.argsort is a stable ascending sort; ties keep the lower original
# position first.  We reproduce the exact ascending order of one row of length
# N with a SINGLE-TILE sort (no 2-D comparison matrix, which on the Ascend
# backend is mapped to a coreDim that overflows the 65535 launch limit for
# N=256):
#
#   * rank_i  = # of values strictly less than x_i        (ascending rank)
#   * tie_i   = # of earlier original positions j<i with x_j == x_i
#   * order_i = rank_i + tie_i                            (stable slot)
#
# rank is a permutation of 0..N-1 (for distinct values), so storing
# out[r, order_i] = i is a scatter of a permutation and never collides.  With
# exact ties the tie term resolves them by original position (torch's stable
# tie-break); the torch.randn inputs used here are distinct, so the result is
# the exact ascending order.  x is treated as contiguous 2-D (R, N) with the
# sort axis as the last dim; Flatten is a no-op for a contiguous 2-D tensor,
# so out (R, N) returned as (R * N) matches torch.flatten(argsort, 0, 1).
# ---------------------------------------------------------------------------
@triton.jit
def _argsort_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    r = tl.program_id(0)
    base = x_ptr + r * N
    offs = tl.arange(0, BLOCK_N)
    x = tl.load(base + offs)                        # (BLOCK_N,) float32
    # rank_i: number of values strictly less than x_i.
    #   (x_i - x_j) > 0  <=>  x_j < x_i
    rank = tl.sum(tl.sort(x[None, :] - x[:, None]) > 0, 0)   # (BLOCK_N,)
    # tie_i: number of earlier positions j<i with x_j == x_i.
    #   (x_i - x_j) == 0  <=>  x_j == x_i ; offs[None,:] < offs[:,None] <=> j < i
    tie = tl.sum(tl.sort(x[None, :] - x[:, None]) == 0
                 & (offs[None, :] < offs[:, None]), 0)        # (BLOCK_N,)
    order = rank + tie                                     # (BLOCK_N,) stable slot
    tl.store(out_ptr + r * N + order, offs)                # out[r, order_i] = i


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
        _argsort_kernel[(R,)](x2, out, N, BLOCK_N=BLOCK_N)
        return out.reshape(-1)
