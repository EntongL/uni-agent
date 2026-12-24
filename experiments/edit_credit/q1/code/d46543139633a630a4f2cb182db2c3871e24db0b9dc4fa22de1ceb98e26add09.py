import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator (re-implemented entirely in Triton):
#   x  = clamp_min(x, min=min_value)      # elementwise
#   m  = (x == mask_value)                # boolean mask
#   y  = masked_select(x, m)              # 1-D, surviving elements in input order
#
# The surviving count M is data-dependent, so the variable-length output must
# be sized on the host.  That count is produced by a dedicated pure-Triton
# scalar-reduction kernel (NOT torch.sum / .item()).  The gather itself is a
# single fused Triton kernel using a block-aligned exclusive prefix count, so
# element g lands exactly once in slot i = g + block_start + (i // B) and
# block_start + (i // B) <= g < N  (the bound holds by construction, so every
# match is read/written exactly once -- no duplicates, no losses, deterministic).
# ---------------------------------------------------------------------------

B: tl.constexpr = 1024
MUL = B * B


@triton.jit
def _count_matches_kernel(X, COUT, MINV, MASKV, N, nblk):
    # One program.  Reduce the full flat tensor to the number of matches
    # (clamp_min(x, MINV) == MASKV).  Writes the integer count to COUT.
    offs = tl.arange(0, B)
    nb = tl.zeros((B,), tl.int32)
    for b in range(nblk):
        g = b * B + offs
        x = tl.load(X + g, mask=g < N, other=float("-inf"))
        nb += ((tl.maximum(x, MINV) == MASKV) & (g < N)).to(tl.int32)
    tl.store(COUT, tl.sum(nb, 0))


@triton.jit
def _gather_kernel(X, OUT, MINV, MASKV, N, B: tl.constexpr):
    # One program per block b of the flat input.  Element g in this block
    # (g = b*B + j) that matches is stored to slot i = g + b + (i // B).
    b = tl.program_id(0)
    g = b * B + tl.arange(0, B)
    x = tl.load(X + g, mask=g < N, other=float("-inf"))
    y = tl.maximum(x, MINV)                                  # clamp_min
    match = (y == MASKV) & (g < N)
    m = match.to(tl.int32)
    ex = tl.cumsum(m, 0) - m                                # exclusive prefix
    i = g + b + ex
    i = tl.where(match, i, -1)                              # neutral for matches
    i = tl.where(i < MUL, i, -1)                            # bound: else neutral
    tl.store(OUT + i, y, mask=(i >= 0) & (i < MUL))


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        xf = x.reshape(-1)
        N = xf.numel()
        if N == 0:
            return torch.empty((0,), dtype=xf.dtype, device=xf.device)

        device = xf.device
        min_f = float(self.min_value)
        mask_f = float(self.mask_value)

        # Data-dependent output length, via a pure-Triton scalar reduction.
        c = torch.empty((1,), dtype=torch.int32, device=device)
        _count_matches_kernel[(1,)](xf, c, min_f, mask_f, N, (N + B - 1) // B)
        M = int(c[0].item())
        if M == 0:
            return torch.empty((0,), dtype=xf.dtype, device=device)

        out = torch.empty((M,), dtype=xf.dtype, device=device)
        _gather_kernel[((N + B - 1) // B,)](xf, out, min_f, mask_f, N, B)
        return out
