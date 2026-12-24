import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(x_ptr, out_ptr, idx_ptr, M: tl.constexpr, S: tl.constexpr):
    # Sort one row (length M) of erf(x) ascending.
    # Values come from tl.sort (bitonic network, ascending, low-register).
    # The index of each sorted value is its rank among distinct values,
    # recovered by counting strictly-smaller values through a 3-level radix
    # (M -> S -> S/4 -> 1) so no single reduction exceeds a small tile.
    row = tl.program_id(0)
    m = tl.arange(0, M)
    s = tl.arange(0, S)
    q = tl.arange(0, S // 4)
    base = row * M + m

    x = tl.load(x_ptr + base)
    v = tl.math.erf(x)
    sv = tl.sort(v)  # ascending, length M

    # ---- rank = number of strictly-smaller values, via radix over sv ----
    # level 1: count of sv[m] smaller than each of S sample values sv[s]
    l1 = tl.sum(tl.where(sv[:, None] < sv[None, :], 1, 0), axis=0)  # [S]
    # level 2: count of l1[s] smaller than each of S/4 sample values l1[q]
    l2 = tl.sum(tl.where(l1[:, None] < l1[None, :], 1, 0), axis=0)  # [S/4]
    # level 3: rank of each sv[m] = # l1 < sv[m] + # l2 < sv[m] - 1
    less_l1 = tl.sum(tl.where(l1[:, None] < sv[None, :], 1, 0), axis=0)  # [M]
    less_l2 = tl.sum(tl.where(l2[:, None] < sv[None, :], 1, 0), axis=0)  # [M]
    rank = less_l1 + less_l2 - 1

    tl.store(out_ptr + base, sv)
    tl.store(idx_ptr + base, rank.to(tl.int64))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, M = x.shape
        out = torch.empty_like(x)
        idx = torch.empty((B, M), dtype=torch.int64, device=x.device)
        S = 32
        _erf_sort_kernel[(B,)](x, out, idx, M=M, S=S)
        return out, idx
