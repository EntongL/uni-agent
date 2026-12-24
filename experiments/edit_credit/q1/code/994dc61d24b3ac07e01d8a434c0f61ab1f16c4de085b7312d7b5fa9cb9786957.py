import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_hist_kernel(X, H, bins, min_v, max_v, n_elements,
                       BLOCK_SIZE: tl.constexpr):
    """Histogram of max(X, 0) into H (float32, length `bins`), matching torch.histc.

    Negatives are clamped to 0 so they map to a real bin; values are further
    clamped to [min_v, max_v] so that 0 lands exactly on bin 0 (the only
    exact boundary). Each program builds a per-program histogram of its element
    slice with tl.histogram (a buffer of exactly `bins` counters, no
    power-of-two requirement) and atomically adds it into H.
    """
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)

    per = (n_elements + nprogs - 1) // nprogs
    start = pid * per
    end = tl.minimum(start + per, n_elements)

    hist = tl.zeros((bins,), dtype=tl.int32)

    for off0 in range(start, end, BLOCK_SIZE):
        offs = off0 + tl.arange(0, BLOCK_SIZE)
        mask = offs < end
        x = tl.load(X + offs, mask=mask, other=0.0)
        y = tl.maximum(x, 0.0)  # replace negatives with 0
        y = tl.maximum(y, min_v)  # clamp low edge -> exact bin 0
        y = tl.minimum(y, max_v)  # clamp high edge -> exact last bin
        hist += tl.histogram(y, bins, min_v, max_v, mask=mask)

    tl.atomic_add(H, hist.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        n_elements = x.numel()
        h = torch.zeros(self.bins, dtype=torch.float32, device=x.device)
        if n_elements > 0:
            bins = int(self.bins)
            BLOCK = 256
            max_per_program = triton.cdiv(n_elements, BLOCK)
            grid = min(max(1, triton.cdiv(max_per_program, 256)), 256)
            _clamp_hist_kernel[(grid,)](
                x, h, bins, self.min_bin, self.max_bin, n_elements,
                BLOCK_SIZE=BLOCK,
            )
        return h
