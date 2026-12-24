import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(X, H,
                  n_elements, bins, min_val, max_val,
                  BLOCK_SIZE: tl.constexpr):
    """Compute histc(max(x,0), bins, min_val, max_val) via per-element atomic adds.

    Bin convention matches torch.histc: bin b in [0, bins-1] covers
    [min + b*width, min + (b+1)*width); the last bin is closed on the right so
    the max value lands in bin (bins-1). Values below min (after clamping the
    input to >=0 with max) or out of range are ignored (counted in no bin).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    v = tl.load(X + offs, mask=mask, other=0.0)
    v = tl.maximum(v, 0.0)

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
        )
        return hist
