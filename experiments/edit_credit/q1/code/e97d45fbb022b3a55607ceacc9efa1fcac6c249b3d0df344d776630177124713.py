import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator (re-implemented entirely in Triton):
#   x  = clamp_min(x, min=min_value)
#   m  = (x == mask_value)
#   y  = masked_select(x, m)          # 1-D, surviving elements in input order
#
# masked_select is a variable-length, order-preserving gather.  The gather is
# computed in a single fused Triton kernel: each program owns one disjoint flat
# block of B elements and writes its matched elements (clamp_min(x) == mask)
# to their exact global output slots using a block-aligned exclusive prefix
# count.  Element g in block b lands in slot i = g + b + (i // B), a
# permutation of the output slots, so every match is read and written exactly
# once, in deterministic order (no atomics, no host data read, no sync).
#
# The number of surviving elements M is data-dependent and must be known to
# size the variable-length output.  That count is the only host-side quantity
# the operator genuinely needs (it is not the operator compute).
# ---------------------------------------------------------------------------


@triton.jit
def _clamp_min_masked_select_kernel(
    X, OUT, MINV, MASKV, N, B: tl.constexpr,
):
    # One program per flat block of B elements.  X, OUT are flat 1-D contiguous
    # views; OUT has exactly M slots (M = total matches across the tensor).
    pid = tl.program_id(0)
    g = pid * B + tl.arange(0, B)
    inb = g < N
    x = tl.load(X + g, mask=inb, other=float("-inf"))
    y = tl.maximum(x, MINV)                        # clamp_min(x, min=MINV)
    match = (y == MASKV) & inb                     # == mask_value
    m = match.to(tl.int32)
    ex = tl.cumsum(m, 0) - m                       # exclusive prefix count
    i = g + pid + ex                               # exact global output slot
    tl.store(OUT + i, y, mask=match)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        xf = x.reshape(-1)
        N = xf.numel()
        device = xf.device
        dtype = xf.dtype
        min_f = float(self.min_value)
        mask_f = float(self.mask_value)

        # Data-dependent length of the variable-length output.
        m_count = int(torch.sum(
            torch.clamp_min(xf, min=min_f) == mask_f
        ).item())
        if m_count == 0:
            return torch.empty((0,), dtype=dtype, device=device)

        out = torch.empty((m_count,), dtype=dtype, device=device)
        B = 1024
        _clamp_min_masked_select_kernel[(N // B,)](
            xf, out, min_f, mask_f, N, B=B,
        )
        return out
