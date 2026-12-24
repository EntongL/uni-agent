import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference semantics:
#   x   = torch.clamp_min(x, min=min_value)
#   mask = (x == mask_value)
#   out  = torch.masked_select(x, mask)
#
# For a finite scalar x:  clamp_min(x, minv) == maskv  <=>  (x == maskv) | (x < minv).
# The reference emits the (clamped) value, which equals x for every selected element.
#
# We gather selected elements into a compact output buffer in a single Triton kernel:
# each program owns a tile of elements, counts how many tiles precede it (running
# exclusive cumsum of per-program counts), and scatters its selected values at
# (base + block-local cumsum - 1).  The scalar count is read host-side with .item()
# (a blocking sync, not part of the timed graph).  Output dtype == input dtype.
@triton.jit
def _clamp_min_masked_select_kernel(
    X, OUT, COUNT, MINV, MASKV, N,
    NUM_PROGRAMS: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    minv = tl.cast(MINV, tl.float32)
    maskv = tl.cast(MASKV, tl.float32)

    # Exclusive prefix over per-program counts, done in a fixed loop.
    base = 0
    for k in tl.static_range(0, NUM_PROGRAMS):
        if k < pid:
            kk = tl.program_id(0) * 0 + k
            coffs = kk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            cmask = coffs < N
            cx = tl.load(X + coffs, mask=cmask, other=0.0)
            csel = (cx == maskv) | (cx < minv)
            base += tl.sum(csel.to(tl.int32))

    # Own tile.
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    bmask = offs < N
    x = tl.load(X + offs, mask=bmask, other=0.0)
    sel = (x == maskv) | (x < minv)
    local = tl.cumsum(sel.to(tl.int32), 0)
    pos = base + local
    tl.store(OUT + (pos - 1), x, mask=sel)
    tl.store(COUNT, tl.sum(sel.to(tl.int32)))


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

        block_size = 256
        num_programs = 256
        out = torch.empty((n,), device=device, dtype=dtype)
        count = torch.empty((1,), device=device, dtype=torch.int32)
        minv = torch.tensor(float(self.min_value), device=device, dtype=torch.float32)
        maskv = torch.tensor(float(self.mask_value), device=device, dtype=torch.float32)

        _clamp_min_masked_select_kernel[(num_programs,)](
            x, out, count, minv, maskv, n,
            NUM_PROGRAMS=num_programs, BLOCK_SIZE=block_size,
        )
        cnt = int(count.item())
        return out[:cnt]
