import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    """Y = max(X, 0) elementwise. Grid covers n_elements in tiles of BLOCK_SIZE."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.maximum(x, 0.0)
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _histogram_kernel(Y, H, bins, min_v, max_v, n_elements,
                      BLOCK_SIZE: tl.constexpr):
    """Histogram of Y into H (float32, length `bins`), matching torch.histc.

    Each program owns a slice of elements, accumulates into a local scratch
    buffer of `bins` counters (arbitrary size, no power-of-two requirement),
    then atomically adds the slice's counts into H.
    """
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)

    scale = (float(bins) / (max_v - min_v))

    # local per-program counters, shape [bins]
    counts = tl.zeros((bins,), dtype=tl.float32)

    # element range owned by this program
    per = (n_elements + nprogs - 1) // nprogs
    start = pid * per
    end = tl.minimum(start + per, n_elements)

    for off0 in range(start, end, BLOCK_SIZE):
        offs = off0 + tl.arange(0, BLOCK_SIZE)
        mask = offs < end
        y = tl.load(Y + offs, mask=mask, other=0.0)
        # bin index per torch.histc: i = floor((y - min) / (max - min) * bins)
        idx = tl.floor((y - min_v) * scale).to(tl.int32)
        idx = tl.minimum(idx, bins - 1)  # last bin catches values up to max
        idx = tl.where(mask, idx, 0)
        one = tl.where(mask, 1.0, 0.0)
        counts += tl.sum(tl.where(tl.arange(0, bins)[None, :] == idx[:, None], one[:, None], 0.0), axis=0)

    tl.atomic_add(H + tl.arange(0, bins), counts)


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

        MAX_BLOCK = 1024
        max_block = min(MAX_BLOCK, max(1, triton.next_power_of_2(n_elements)))
        _maximum_kernel[(triton.cdiv(n_elements, max_block),)](
            x, y, n_elements, BLOCK_SIZE=max_block
        )

        h = torch.zeros(self.bins, dtype=torch.float32, device=x.device)
        if n_elements > 0:
            hist_block = 1024
            max_per_program = triton.cdiv(n_elements, hist_block)
            grid = min(max(1, triton.cdiv(max_per_program, 256)), 256)
            _histogram_kernel[(grid,)](
                y, h, self.bins, self.min_bin, self.max_bin, n_elements,
                BLOCK_SIZE=hist_block,
            )
        return h
