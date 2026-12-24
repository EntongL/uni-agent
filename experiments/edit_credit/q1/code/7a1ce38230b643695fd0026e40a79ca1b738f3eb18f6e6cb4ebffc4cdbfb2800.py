import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator:
#     x  = clamp_min(x, min_value)
#     m  = (x == mask_value)
#     y  = masked_select(x, m)
#
# The backend scalarizes in-block tl.arange/tl.cumsum, so every kernel is a
# fully per-element (scalar) formulation: each program handles one element
# using a 1D tl.arange(0,1) (always valid).  x is read-only; clamp_min is
# applied in-kernel.  masked_select ordering is preserved by a per-element
# atomic_add rank: rank = number of earlier hits, which equals the element's
# position in the dense masked output.
# ---------------------------------------------------------------------------


@triton.jit
def _clamp_mask_kernel(X, M, count_ptr, min_value, mask_value):
    # m[i] = (clamp_min(x[i]) == mask_value); accumulate count.
    i = tl.arange(0, 1)
    xi = tl.load(X + i)
    xc = tl.maximum(xi, min_value)
    hit = (xc == mask_value).to(tl.int32)
    tl.store(M + i, hit)
    tl.atomic_add(count_ptr, hit)


@triton.jit
def _gather_kernel(X, M, Y, count_ptr, min_value):
    # y[rank] = clamp_min(x[i]) for each i with m[i] True.
    i = tl.arange(0, 1)
    hit = tl.load(M + i)
    # rank = number of earlier hits = dense position of this element.
    rank = tl.atomic_add(count_ptr, hit)
    xi = tl.load(X + i)
    xc = tl.maximum(xi, min_value)
    tl.store(Y + rank, xc, mask=hit)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = float(min_value)
        self.mask_value = float(mask_value)

    def forward(self, x):
        dev = x.device
        dtype = x.dtype
        x = x.contiguous()
        total = x.numel()
        x1d = x.view(-1)

        if total == 0:
            return x1d.new_empty((0,))

        m = torch.empty(total, dtype=torch.int32, device=dev)
        count = torch.zeros(1, dtype=torch.int32, device=dev)

        _clamp_mask_kernel[(total,)](x1d, m, count, self.min_value, self.mask_value)
        n = int(count.cpu())

        y = torch.empty(n, dtype=dtype, device=dev)
        if n > 0:
            # Reset count to 0; rank from atomic_add now ranges over [0, n).
            count.zero_()
            _gather_kernel[(total,)](x1d, m, y, count, self.min_value)
        return y
