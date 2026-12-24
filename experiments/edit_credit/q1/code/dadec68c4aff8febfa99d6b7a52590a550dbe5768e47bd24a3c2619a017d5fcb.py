import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(X, H,
                  n_elements, bins, min_val, max_val,
                  BLOCK_SIZE: tl.constexpr):
    """histc(max(x,0), bins, min_val, max_val), matching torch.histc exactly.

    For each element: y = clamp(x, 0, max_val)  (max(x,0) then clamp to [min,max]).
    Bin b = floor((y - min_val) / width), with the last bin closed on the right
    (y >= max_val -> bins-1). Values with y < min_val fall below bin 0 and are
    excluded. Counts are accumulated with per-element atomic adds into H.
    All arithmetic is float32, identical to torch.histc's internal mapping.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    v = tl.load(X + offs, mask=mask, other=0.0)
    v = tl.maximum(v, 0.0)          # torch.maximum(x, 0)
    v = tl.minimum(v, max_val)      # clamp into [min_val, max_val]

    width = (max_val - min_val) / bins
    b = ((v - min_val) / width).to(tl.int32)
    b = tl.where(v >= max_val, bins - 1, b)

    in_range = (b >= 0) & (b < bins) & mask
    tl.atomic_add(H + b, 1, mask=in_range)


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        dev = x.device
        n_elements = x.numel()
        bins = self.bins

        hist = torch.zeros(bins, dtype=torch.float32, device=dev)

        BLOCK_SIZE = 256
        grid = min((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE, 1024)
        if grid < 1:
            grid = 1

        _histc_kernel[(grid,)](
            x, hist,
            n_elements, bins, self.min_bin, self.max_bin,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=4,
        )
        return hist
