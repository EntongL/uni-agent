import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_clamp_kernel(X, OUT, N, BINS: tl.constexpr, MIN, MAX, BLOCK_SIZE: tl.constexpr):
    # Each program handles a disjoint strided subset of the flattened input, so
    # every element is counted exactly once and every output bin is written once.
    inv = 1.0 / (MAX - MIN)
    zero = tl.full((), 0.0, tl.float32)
    bin_idx = tl.arange(0, BINS)
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    acc = tl.zeros((BINS,), dtype=tl.int32)
    for base in tl.range(pid * BLOCK_SIZE, N, nprog * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        y = tl.maximum(x, zero)
        # Replicate torch.histc binning exactly: below MIN -> bin 0,
        # at/above MAX -> bin BINS-1.
        b = tl.floor((y - MIN) * inv).to(tl.int32)
        b = tl.maximum(b, 0)
        b = tl.minimum(b, BINS - 1)
        acc += tl.histogram(b, BINS)
    tl.store(OUT + bin_idx, acc.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        n = x.numel()
        out = torch.empty((self.bins,), dtype=torch.int64, device=x.device)
        if n > 0:
            xflat = x.reshape(-1)
            _histc_clamp_kernel[(256,)](
                xflat, out, n, self.bins, self.min_bin, self.max_bin,
                BLOCK_SIZE=1024,
            )
        return out
