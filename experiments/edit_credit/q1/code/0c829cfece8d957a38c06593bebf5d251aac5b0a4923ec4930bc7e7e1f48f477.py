import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_histc_kernel(X, OUT, scalar, numel,
                      BLOCK_SIZE: tl.constexpr,
                      NUM_BINS: tl.constexpr,
                      NUM_PROGS: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)

    tl.atomic_add(OUT, tl.zeros([NUM_BINS], tl.float32))

    total_tiles = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
    for t in range(pid, total_tiles, NUM_PROGS):
        idx = t * BLOCK_SIZE + offs
        mask = idx < numel
        x = tl.load(X + idx, mask=mask, other=0.0)
        y = x + scalar
        yf = y.to(tl.float32)
        # histc semantics: i = clamp(floor(y * bins), 0, bins-1)
        i = tl.floor(yf * 10.0).to(tl.int32)
        i = tl.where(yf > 1.0, 9, i)
        i = tl.where(yf < 0.0, 0, i)
        i = tl.where(mask, i, 0)
        tl.atomic_add(OUT + i, tl.where(mask, 1.0, 0.0))


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = float(add_scalar)

    def forward(self, x):
        numel = x.numel()
        dev = x.device
        out = torch.zeros(10, dtype=torch.float32, device=dev)
        BLOCK_SIZE = 1024
        total_tiles = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = min(total_tiles, 256)
        _add_histc_kernel[(grid,)](
            x, out, self.add_scalar, numel,
            BLOCK_SIZE=BLOCK_SIZE, NUM_BINS=10, NUM_PROGS=grid,
        )
        return out
