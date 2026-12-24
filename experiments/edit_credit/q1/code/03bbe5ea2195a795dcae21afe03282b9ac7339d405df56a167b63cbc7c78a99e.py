import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(X, H,
                  n_elements, bins, min_val, max_val,
                  BLOCK_SIZE: tl.constexpr):
    """Compute histc(max(x,0), bins, min_val, max_val).

    Each program processes a strided chunk of the flattened tensor, builds a
    partial per-bin count in registers, then atomically adds it into H.
    Bin convention matches torch.histc: bin b in [0, bins-1] covers
    [min + b*width, min + (b+1)*width); the last bin is closed on the right
    so the max value lands in bin (bins-1).
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    # strided (block-cyclic) partition so every program gets ~n_elements/nprog
    chunk = (n_elements + nprog - 1) // nprog
    start = pid * chunk
    end = tl.minimum(start + chunk, n_elements)

    width = (max_val - min_val) / bins

    acc = tl.zeros((bins,), dtype=tl.int32)
    offs = start
    while offs < end:
        idx = offs + tl.arange(0, BLOCK_SIZE)
        mask = idx < end
        v = tl.load(X + idx, mask=mask, other=0.0)
        v = tl.maximum(v, 0.0)
        b = ((v - min_val) / width).to(tl.int32)
        b = tl.where(v >= max_val, bins - 1, b)
        b = tl.where((b < 0) | (b >= bins), 0, b)
        for j in tl.static_range(BLOCK_SIZE):
            acc += (b == j)
        offs += BLOCK_SIZE

    tl.atomic_add(H + tl.arange(0, bins), acc)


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
        # one program per BLOCK_SIZE elements (capped), strided over the tensor
        grid = min((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE, 1024)
        if grid < 1:
            grid = 1

        _histc_kernel[(grid,)](
            x, hist,
            n_elements, bins, self.min_bin, self.max_bin,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return hist
