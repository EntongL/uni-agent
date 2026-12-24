import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, idx_ptr, n, scalar, BLOCK: tl.constexpr):
    """Add ``scalar`` to every element of the flattened input and produce the
    ascending-sorted values (and the matching index permutation) in one launch.

    The whole vector lives in a single program's register tile (grid of 1).
    Sorting is a duplicate-safe counting sort over the value ranks: for each
    element we count how many values are strictly smaller, plus how many
    earlier elements tie it (the original position), which is exactly the
    destination slot and the original index.  Padded lanes beyond ``n`` carry
    ``+inf`` and a large original position so they sink to the end and never
    displace real data.
    """
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    x = x + scalar
    x = tl.where(mask, x, float("inf"))
    orig = tl.where(mask, offs, float("inf"))

    # rank[k] = #{j : x[j] < x[k]} + #{j < k : x[j] == x[k]}  (duplicate-safe)
    lt = (x[None, :] < x[:, None]).to(tl.int32)
    eq = (x[None, :] == x[:, None]).to(tl.int32)
    eq = eq * (offs[None, :] < offs[:, None])
    rank = tl.sum(lt + eq, axis=1)

    slot = tl.zeros((BLOCK,), dtype=x.dtype)
    idx = tl.zeros((BLOCK,), dtype=tl.int32)
    for k in range(BLOCK):
        r = tl.sum(tl.where(offs == k, rank, 0))
        slot = tl.where(offs == r, x[k], slot)
        idx = tl.where(offs == r, orig[k], idx)

    tl.store(out_ptr + offs, slot, mask=mask)
    tl.store(idx_ptr + offs, idx, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        idx = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        BLOCK = triton.next_power_of_2(n)
        _add_sort_kernel[(1,)](x, out, idx, n, self.scalar, BLOCK=BLOCK)
        return out, idx
