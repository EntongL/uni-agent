import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_histc_kernel(
    x_ptr,
    hist_ptr,
    N,
    clip_min,
    clip_max,
    bins,
    BLOCK_SIZE: tl.constexpr,
    BINS_POW2: tl.constexpr,
):
    # Deterministic, race-free clip + histc.
    #
    # Each program owns a strided, disjoint set of elements of the flattened
    # [N] tensor.  For every element in its set it clips into [clip_min,
    # clip_max], computes the torch.histc bin index, and accumulates a LOCAL
    # per-bin count in registers (a vector of length BINS_POW2, the next power
    # of two >= bins) using a one-hot mask + tl.sum.  No atomics are used while
    # building the local histogram, so there is no read/write race and the
    # per-program result is exact.
    #
    # At the end each program atomically adds its BINS_POW2 local counts into
    # the shared histogram, masking out lanes >= bins.  The only shared-memory
    # traffic is one atomic_add per (program, bin); integer counts sum to the
    # same total regardless of order, so the result is deterministic.
    #
    # torch.histc binning uses the FULL range (max - min), NOT the per-bin
    # width:  idx = floor((xc - min) / (max - min) * bins).  Dividing by the
    # per-bin width AND multiplying by bins would double-count by a factor of
    # bins and push nearly every element into the last bin.
    inv_range = 1.0 / (clip_max - clip_min)

    # local per-bin accumulator, shape (BINS_POW2,)
    local = tl.zeros((BINS_POW2,), dtype=tl.float32)

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    # each program strides through the tensor in BLOCK_SIZE tiles so that the
    # grid can be small (fixed) while still covering all N elements.
    for start in range(pid * BLOCK_SIZE, N, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        # torch.clip(x, min=clip_min, max=clip_max)
        xc = tl.minimum(tl.maximum(x, clip_min), clip_max)
        # torch.histc binning:
        #   idx = floor((xc - min) / (max - min) * bins)
        #   idx = min(idx, bins - 1); idx = max(idx, 0)
        idx = tl.floor((xc - clip_min) * inv_range * bins).to(tl.int32)
        idx = tl.minimum(idx, bins - 1)
        idx = tl.maximum(idx, 0)
        idx = tl.where(mask, idx, 0)
        # one-hot per element across BINS_POW2 lanes, then sum over the tile.
        b_offs = tl.arange(0, BINS_POW2)
        onehot = (idx[:, None] == b_offs[None, :]).to(tl.float32)
        local += tl.sum(onehot, axis=0)

    # scatter this program's local bin counts into the shared histogram.
    b_offs = tl.arange(0, BINS_POW2)
    bmask = b_offs < bins
    tl.atomic_add(hist_ptr + b_offs, local, mask=bmask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, clip_min, clip_max, bins):
        super().__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.bins = bins

    def forward(self, x):
        N = x.numel()
        bins = self.bins
        dev = x.device
        hist = torch.zeros((bins,), dtype=torch.float32, device=dev)

        BLOCK_SIZE = 256
        BINS_POW2 = _next_pow2(bins)
        # fixed, small grid; each program strides through the tensor.
        # keep grid well below 65535 and independent of N.
        grid = (8,)
        _clip_histc_kernel[grid](
            x, hist, N,
            float(self.clip_min), float(self.clip_max), bins,
            BLOCK_SIZE=BLOCK_SIZE,
            BINS_POW2=BINS_POW2,
        )
        return hist
