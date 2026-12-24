import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_stage1(X, PARTIAL, N, BINS: tl.constexpr, MIN, MAX, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    inv = 1.0 / (MAX - MIN)
    zero = tl.full((), 0.0, tl.float32)
    one_i = tl.full((), 1, tl.int32)
    bin_idx = tl.arange(0, BINS)

    acc = tl.zeros((BINS,), dtype=tl.int32)
    for base in tl.range(pid, N, nprog * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        y = tl.maximum(x, zero)
        b = tl.floor((y - MIN) * inv).to(tl.int32)
        b = tl.where(y >= MIN, b, 0)
        b = tl.where(y < MAX, b, BINS - 1)
        hit = (b == bin_idx.to(tl.int32)) & mask
        hit2 = tl.reshape(hit, (BINS, BLOCK_SIZE))
        acc += tl.sum(hit2, axis=1)
    tl.store(PARTIAL + pid * BINS + bin_idx, acc)


@triton.jit
def _histc_stage2(PARTIAL, OUT, BINS: tl.constexpr, GRID: tl.constexpr):
    b = tl.arange(0, BINS)
    total = tl.zeros((BINS,), dtype=tl.int32)
    for g in tl.static_range(GRID):
        total = total + tl.load(PARTIAL + g * BINS + b)
    tl.store(OUT + b, total.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        n = x.numel()
        bins = self.bins
        xflat = x.reshape(-1)
        partial = torch.zeros((256, bins), dtype=torch.int32, device=x.device)
        out = torch.empty((bins,), dtype=torch.int64, device=x.device)
        _histc_stage1[(256,)](xflat, partial, n, bins, self.min_bin, self.max_bin, BLOCK_SIZE=128)
        _histc_stage2[(1,)](partial, out, bins, 256)
        return out
