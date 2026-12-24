import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_clamp_kernel(X, OUT, N, BINS, MIN, MAX, BLOCK_SIZE: tl.constexpr):
    inv = 1.0 / (MAX - MIN)
    zero = tl.full((), 0.0, tl.float32)
    one_i = tl.full((), 1, tl.int32)
    binsv = tl.arange(0, BINS)

    acc = tl.zeros((BINS,), dtype=tl.int32)
    for base in tl.range(0, N, BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        y = tl.maximum(x, zero)
        b = tl.floor((y - MIN) * inv).to(tl.int32)
        b = tl.where(y >= MIN, b, 0)
        b = tl.where(y < MAX, b, BINS - 1)
        hit = (b == binsv.to(tl.int32)) & mask
        acc += tl.sum(hit, axis=0)
    tl.store(OUT + binsv, acc.to(tl.int64))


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
            _histc_clamp_kernel[(1,)](
                xflat, out, n, self.bins, self.min_bin, self.max_bin,
                BLOCK_SIZE=1024,
            )
        return out
