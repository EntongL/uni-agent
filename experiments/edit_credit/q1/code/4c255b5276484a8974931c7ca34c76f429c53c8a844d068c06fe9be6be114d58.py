import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice as tld


@triton.jit
def _fmod_any_kernel(X, OUT, divisor, tolerance, n_elements, BLOCK_SIZE: tl.constexpr):
    # Each program scans a strided set of tiles so a bounded program count covers
    # arbitrarily large inputs without exceeding the program-count launch limit.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    running = tl.zeros((), tl.int32)
    tile_stride = npg * BLOCK_SIZE
    for base in tl.range(pid * BLOCK_SIZE, n_elements, tile_stride):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask, other=0.0)
        xf = tld.fmod(x, tl.full((), divisor, tl.float32))
        gt_tile = tl.max((xf > tolerance).to(tl.int32), 0)
        running = running | gt_tile
    if running != 0:
        tl.atomic_or(OUT, tl.full((), 1, tl.int32))


class ModelNew(nn.Module):
    def __init__(self, divisor, tolerance):
        super().__init__()
        self.divisor = divisor
        self.tolerance = tolerance

    def forward(self, x):
        dev = x.device
        acc = torch.zeros(1, dtype=torch.int32, device=dev)
        xflat = x.reshape(-1)
        n = int(xflat.numel())
        if n == 0:
            # torch.any(empty) -> False
            return torch.zeros((), dtype=torch.bool, device=dev)
        BLOCK_SIZE = 1024
        progs_needed = triton.cdiv(n, BLOCK_SIZE)
        grid = (progs_needed,)
        _fmod_any_kernel[grid](xflat, acc, float(self.divisor), float(self.tolerance), n,
                               BLOCK_SIZE=BLOCK_SIZE)
        res = (acc.reshape(1)[0] != 0).to(torch.bool).reshape(())
        return res
