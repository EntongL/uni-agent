import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _elu(x):
    return tl.where(x > 0.0, x, 1.0 - tl.exp(-x))


@triton.jit
def _topk_elu_kernel(X, Out, n_elem, k, BLOCK_SIZE: tl.constexpr):
    """Single program computes global top-k values (descending) of X, applies ELU."""
    base = tl.arange(0, BLOCK_SIZE)
    cur_min = tl.full((), float('-inf'), tl.float32)   # min of current k set = global k-th value
    sel = tl.zeros((BLOCK_SIZE,), tl.float32)          # current top-k values

    # Pass A: find global k-th largest value (threshold).
    # A new element is in top-k iff it is strictly greater than current threshold.
    # (torch.topk tie ordering is unspecified; strict-greater reproduces it for distinct floats.)
    for off in range(0, n_elem, BLOCK_SIZE):
        ptrs = off + base
        mask = ptrs < n_elem
        x = tl.load(X + ptrs, mask=mask)
        in_set = (x > cur_min) & mask
        sel = tl.where(in_set, x, sel)
        cur_min = tl.min(sel, 0)

    # Pass B: collect all elements strictly greater than threshold (top-k set), sort desc.
    thr = cur_min
    for off in range(0, n_elem, BLOCK_SIZE):
        ptrs = off + base
        mask = ptrs < n_elem
        x = tl.load(X + ptrs, mask=mask)
        in_set = (x > thr) & mask
        sel = tl.where(in_set, x, sel)

    # Descending stable rank sort by value with per-value counter tie-break.
    order = tl.argsort(-sel, stable=True)
    sel_sorted = tl.gather(sel, order, 0)

    val = sel_sorted[base]
    cnt = tl.cumsum((sel_sorted > val), 0)
    keep = base < cnt + 1
    outv = tl.where(keep, val, float('-inf'))
    tl.store(Out + base, _elu(outv), mask=base < k)


def _triton_topk_elu(x: torch.Tensor, k: int) -> torch.Tensor:
    x2 = x.contiguous().view(-1)
    n_elem = x2.numel()
    out = torch.empty(k, dtype=x2.dtype, device=x2.device)
    _topk_elu_kernel[(1,)](x2, out, n_elem, k, BLOCK_SIZE=1024)
    return out


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k
        self.elu = nn.ELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.k
        if not (isinstance(k, int) and 1 <= k <= x.numel()):
            tv, _ = torch.topk(x, k)
            return self.elu(tv)
        return _triton_topk_elu(x, k)
