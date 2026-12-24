import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(x_ptr, out_ptr, n_elem, k,
                        BLOCK: tl.constexpr, K: tl.constexpr):
    # One program per row.  x has shape (B, n_elem); out has shape (B,).
    # out[row] = nansum of the top-k largest values of the row.
    #
    # torch.topk(x, k, dim=-1) keeps the k largest elements (stable on ties)
    # and treats NaN as "not greater than any value", so NaNs are excluded.
    # We reproduce that by repeatedly:
    #   1. take the max of the still-available elements (NaN / already-removed
    #      lanes masked to -inf so they can never win),
    #   2. add that value to the running sum,
    #   3. remove exactly one occurrence of it by masking the first available
    #      lane that carries it (index tie-break -> matches stable topk).
    row = tl.program_id(0)
    base = x_ptr + row * n_elem
    offs = tl.arange(0, BLOCK)
    row_mask = offs < n_elem
    x = tl.load(base + offs, mask=row_mask, other=float("-inf"))

    # NaN must never be selected; out-of-range lanes likewise.
    available = (x == x) & row_mask

    acc = tl.zeros((), dtype=x.dtype)
    for _kk in tl.static_range(K):
        cur = tl.max(tl.where(available, x, float("-inf")))
        acc += cur
        # first available lane holding the current max (index tie-break)
        is_match = available & (x == cur)
        idx = tl.where(is_match, offs, BLOCK)
        first = tl.min(idx)
        available = available & (offs != first)

    tl.store(out_ptr + row, acc)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super().__init__()
        self.input_size = input_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        n_elem = H * W
        k = self.k
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(n_elem)
        _topk_nansum_kernel[(B,)](x, out, n_elem, k, BLOCK=BLOCK, K=k)
        return out
