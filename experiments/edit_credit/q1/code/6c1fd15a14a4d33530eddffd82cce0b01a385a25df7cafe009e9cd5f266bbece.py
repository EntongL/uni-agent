import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(X, H,
                  n_elements, min_val, max_val,
                  BINS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    """Compute histc(max(x,0), BINS, min_val, max_val).

    Each program handles a contiguous chunk of the flattened tensor, builds a
    per-bin partial histogram with tl.histogram, then atomically adds it into H.
    Bin convention matches torch.histc: bin b in [0, BINS-1] covers
    [min + b*width, min + (b+1)*width); the last bin is closed on the right so
    the max value lands in bin (BINS-1). Values below min (after clamping the
    input to >=0) are excluded from the histogram.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    chunk = (n_elements + nprog - 1) // nprog
    start = pid * chunk
    end = tl.minimum(start + chunk, n_elements)

    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < end
    v = tl.load(X + offs, mask=mask, other=min_val)
    v = tl.maximum(v, 0.0)
    v = tl.minimum(v, max_val)

    hist = tl.histogram(v, bins=BINS, min=min_val, max=max_val, mask=mask)
    tl.atomic_add(H + tl.arange(0, BINS), hist)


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
        nprog = min((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE, 512)
        if nprog < 1:
            nprog = 1

        _histc_kernel[(nprog,)](
            x, hist,
            n_elements, self.min_bin, self.max_bin,
            BINS=bins, BLOCK_SIZE=BLOCK_SIZE,
        )
        return hist
