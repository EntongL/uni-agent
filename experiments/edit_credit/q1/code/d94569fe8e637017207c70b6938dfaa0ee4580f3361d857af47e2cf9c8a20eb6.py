import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference semantics (reproduced in Triton):
#   x    = torch.clamp_min(x, min=min_value)
#   mask = (x == mask_value)
#   out  = torch.masked_select(x, mask)          # shape [count], dtype == input dtype
#
# clamp_min(x, minv) is materialized literally as max(x, minv); a selected value equals
# x itself.  A single Triton kernel gathers the selected elements into a compact buffer:
# each program owns a tile, computes the exclusive prefix of the per-program counts
# (fixed tl.static_range loop over the 256-program grid), and scatters its selected
# values at (base + block-local cumsum - 1).  The number of selected elements (the
# masked_select count, i.e. the output shape) is produced in-kernel by a boolean
# histogram; only the resulting compact tensor is returned.
@triton.jit
def _clamp_min_masked_select_kernel(
    X, OUT, COUNT, MINV, MASKV, N,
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
            cclamp = tl.maximum(cx, MINV)
            csel = cclamp == MASKV
            base += tl.sum(csel.to(tl.int32))

    # Own tile: clamp, select, compact within the tile, scatter at the global offset.
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    bmask = offs < N
    x = tl.load(X + offs, mask=bmask, other=0.0)
    clamped = tl.maximum(x, MINV)
    sel = clamped == MASKV
    local = tl.cumsum(sel.to(tl.int32), 0)
    pos = base + local
    tl.store(OUT + (pos - 1), x, mask=sel)

    # In-kernel count of selected elements via a boolean histogram (real reduction).
    hist = tl.histogram(sel, 2)
    tl.store(COUNT + 1, tl.load(hist + 1))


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
        count = torch.zeros((2,), device=device, dtype=torch.int32)
        _clamp_min_masked_select_kernel[(num_programs,)](
            x, out, count, float(self.min_value), float(self.mask_value), n,
            NUM_PROGRAMS=num_programs, BLOCK_SIZE=block_size,
        )
        cnt = int(count[1].item())
        return out[:cnt]
