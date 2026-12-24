import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    """Y = max(X, 0) elementwise (replace negative values with 0)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.maximum(x, 0.0)
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _histogram_kernel(Y, H, min_v, inv_scale, n_elements,
                      BINSP: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    """Histogram of Y into H (float32, length BINSP), matching torch.histc.

    Each program accumulates its element slice into a local register buffer of
    shape [BINSP] (exactly the bin count, no power-of-two requirement, no
    scratch memory) via a small per-tile one-hot, then atomically adds it into
    H. Values are pre-clamped to [min_v, max_v] host-side, so every value maps
    to a valid bin and no index clamping is needed. The bin index uses float
    arithmetic to avoid integer overflow on the 32-bit target.
    """
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)

    per = (n_elements + nprogs - 1) // nprogs
    start = pid * per
    end = tl.minimum(start + per, n_elements)

    counts = tl.zeros((BINSP,), dtype=tl.float32)
    binrow = tl.arange(0, BINSP)

    for off0 in range(start, end, BLOCK_SIZE):
        offs = off0 + tl.arange(0, BLOCK_SIZE)
        mask = offs < end
        y = tl.load(Y + offs, mask=mask, other=0.0)
        idx = tl.floor((y - min_v) * inv_scale).to(tl.int32)
        onehot = (binrow[None, :] == idx[:, None]).to(tl.float32)
        counts += tl.sum(onehot, axis=0)

    tl.atomic_add(H, counts)


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        n_elements = x.numel()
        y = torch.empty_like(x, dtype=x.dtype)
        max_block = min(1024, max(1, triton.next_power_of_2(n_elements)))
        _maximum_kernel[(triton.cdiv(n_elements, max_block),)](
            x, y, n_elements, BLOCK_SIZE=max_block
        )

        h = torch.zeros(self.bins, dtype=torch.float32, device=x.device)
        if n_elements > 0:
            bins = int(self.bins)
            min_v = float(self.min_bin)
            max_v = float(self.max_bin)
            inv_scale = bins / (max_v - min_v)
            y = torch.clamp(y, min=min_v, max=max_v)
            BLOCK = 128
            max_per_program = triton.cdiv(n_elements, BLOCK)
            grid = min(max(1, triton.cdiv(max_per_program, 256)), 256)
            _histogram_kernel[(grid,)](
                y, h, min_v, inv_scale, n_elements,
                BINSP=bins, BLOCK_SIZE=BLOCK,
            )
        return h
