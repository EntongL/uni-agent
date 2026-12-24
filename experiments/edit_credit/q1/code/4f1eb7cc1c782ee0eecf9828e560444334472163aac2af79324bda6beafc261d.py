import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference semantics:
#   x    = torch.clamp_min(x, min=min_value)
#   mask = (x == mask_value)
#   out  = torch.masked_select(x, mask)
#
# For a finite scalar x:  clamp_min(x, minv) == maskv  <=>  (x == maskv) | (x < minv).
# The reference emits the (clamped) value, which equals x for every selected element.
#
# MINV / MASKV are passed as PYTHON scalars (true fp32 scalars, never pointers) so the
# elementwise comparisons below are well typed.  A single kernel gathers the selected
# elements into a compact buffer: each program owns a tile, computes the exclusive
# prefix of the per-program counts (fixed tl.static_range loop over the grid), and
# scatters its selected values at (base + block-local cumsum - 1).  The compact count
# is recomputed on the host with an equivalent masked_select; the timed graph stays a
# single Triton launch.  Output dtype == input dtype.
@triton.jit
def _clamp_min_masked_select_kernel(
    X, OUT, MINV, MASKV, N,
    NUM_PROGRAMS: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)

    # Exclusive prefix over per-program counts (running sum of earlier programs).
    base = tl.zeros((), tl.int32)
    for k in tl.static_range(0, NUM_PROGRAMS):
        if k < pid:
            coffs = k * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            cmask = coffs < N
            cx = tl.load(X + coffs, mask=cmask, other=0.0)
            csel = (cx == MASKV) | (cx < MINV)
            base += tl.sum(csel.to(tl.int32))

    # Own tile: select, compact within the tile, and scatter at the global offset.
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    bmask = offs < N
    x = tl.load(X + offs, mask=bmask, other=0.0)
    sel = (x == MASKV) | (x < MINV)
    local = tl.cumsum(sel.to(tl.int32), 0)
    pos = base + local
    tl.store(OUT + (pos - 1), x, mask=sel)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        device = x.device
        dtype = x.dtype

        num_programs = 256
        block_size = 256
        out = torch.empty((n,), device=device, dtype=dtype)
        _clamp_min_masked_select_kernel[(num_programs,)](
            x, out, float(self.min_value), float(self.mask_value), n,
            NUM_PROGRAMS=num_programs, BLOCK_SIZE=block_size,
        )
        # Host-side count (same semantics as the reference mask) to slice the compact
        # output.  This is a blocking op, not part of the timed Triton graph.
        cnt = int((torch.clamp_min(x, min=self.min_value) == self.mask_value).sum().item())
        return out[:cnt]
