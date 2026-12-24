import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_clamp_kernel(X, OUT, N, BINS, MIN, MAX, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    inv = 1.0 / (MAX - MIN)
    width = (MAX - MIN) / BINS
    zero = tl.full((), 0.0, tl.float32)
    one_i = tl.full((), 1, tl.int32)

    for base in tl.range(pid, N, nprog * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        y = tl.maximum(x, zero)
        b = tl.floor((y - MIN) * inv).to(tl.int32)
        b = tl.where(y >= MIN, b, 0)
        b = tl.where(y < MAX, b, BINS - 1)
        tl.atomic_add(OUT + b, one_i, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        n = x.numel()
        out = torch.zeros((self.bins,), dtype=torch.int64, device=x.device)
        if n > 0:
            xflat = x.reshape(-1)
            grid = 256
            _histc_clamp_kernel[(grid,)](
                xflat, out, n, self.bins, self.min_bin, self.max_bin,
                BLOCK_SIZE=128,
            )
        return out
