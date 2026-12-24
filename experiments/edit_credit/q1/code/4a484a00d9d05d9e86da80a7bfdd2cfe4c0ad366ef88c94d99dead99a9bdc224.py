import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_any_atomic(X, OUT, n_elements, divisor, tolerance,
                     BLOCK_SIZE: tl.constexpr, XLOOP_UNROLL: tl.constexpr):
    pid = tl.program_id(0)
    hit_here = 0
    # each program handles a strided set of chunks so grid stays small for huge n
    nprog = tl.num_programs(0)
    stride_chunk = BLOCK_SIZE
    base = pid
    # loop over tiles assigned round-robin to this program
    off = base
    step = nprog * BLOCK_SIZE
    while off < n_elements:
        offs = off + tl.arange(0, BLOCK_SIZE)
        msk = offs < n_elements
        xv = tl.load(X + offs, mask=msk, other=0.0)
        fx = tl.fmod(xv, divisor)
        is_hit = (fx > tolerance) & msk
        local_or = tl.max(tl.where(is_hit, 1, 0), 0)
        hit_here = tl.maximum(hit_here, local_or)
        off += step
    tl.atomic_max(OUT, hit_here)


class ModelNew(nn.Module):
    def __init__(self, divisor, tolerance):
        super().__init__()
        self.divisor = divisor
        self.tolerance = tolerance

    def forward(self, x):
        n_elements = int(x.numel())
        xd = x.reshape(-1)
        dev = x.device
        out_buf = torch.zeros(1, device=dev, dtype=torch.int32)
        BLOCK_SIZE = 1024
        # pick grid so that round-robin loop covers n and grid stays bounded
        raw_grid = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        MAX_GRID = 2048
        if raw_grid > MAX_GRID:
            grid = MAX_GRID
        elif raw_grid < 1:
            grid = 1
        else:
            grid = raw_grid
        _fmod_any_atomic[(grid,)](
            xd, out_buf, n_elements,
            float(self.divisor), float(self.tolerance),
            BLOCK_SIZE=BLOCK_SIZE, XLOOP_UNROLL=1,
        )
        return out_buf[0].bool()
