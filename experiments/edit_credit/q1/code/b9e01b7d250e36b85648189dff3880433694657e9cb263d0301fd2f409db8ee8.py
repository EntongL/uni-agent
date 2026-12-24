import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(X, H,
                  n_elements, bins, min_val, max_val,
                  BLOCK_SIZE: tl.constexpr):
    """Histogram of max(x, 0) over [min_val, max_val), matching torch.histc.

    torch.histc semantics:
      - values >= max_val go to the last bin (bins - 1)
      - otherwise bin = floor((v - min_val) / ((max_val - min_val) / bins))
      - values below min_val or >= max_val (but not == max_val) are ignored
    """
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    width = (max_val - min_val) / bins

    for base in tl.range(pid * BLOCK_SIZE, n_elements, nprogs * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements

        v = tl.load(X + offs, mask=mask, other=0.0)
        v = tl.maximum(v, 0.0)              # torch.maximum(x, 0)

        b = tl.floor((v - min_val) / width).to(tl.int32)
        b = tl.where(v >= max_val, bins - 1, b)   # top edge -> last bin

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

        BLOCK_SIZE = 1024
        grid = 256  # fixed grid; each program loops tiles via tl.range

        _histc_kernel[(grid,)](
            x, hist,
            n_elements, bins, self.min_bin, self.max_bin,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return hist
