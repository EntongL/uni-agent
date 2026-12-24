import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(X, Out, BINS: tl.constexpr, MIN_BIN, MAX_BIN, N, BLOCK: tl.constexpr):
    # each program handles a tile of the flattened input
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.maximum(x, 0.0)
    # bin index: floor((y - min) / (max - min) * bins), clamped to [0, bins-1]
    # values >= max go to last bin; values < min (i.e. y<min, but y>=0 so only if min>0) go to bin 0
    idx = ((y - MIN_BIN) / (MAX_BIN - MIN_BIN) * BINS).to(tl.int32)
    idx = tl.minimum(tl.maximum(idx, 0), BINS - 1)
    # accumulate via one-hot atomic add
    one_hot = tl.zeros((BLOCK,), dtype=tl.int32)
    # use where to build one-hot per element
    bin_idx = tl.arange(0, BINS)
    # For each element, add 1 to its bin. Use atomic_add on Out.
    tl.atomic_add(Out + idx, 1, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        z = torch.zeros(self.bins, dtype=torch.float32, device=x.device)
        n = x.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _histc_kernel[grid](x, z, self.bins, self.min_bin, self.max_bin, n, BLOCK=block)
        return z
