import torch
import triton
import triton.language as tl


@triton.jit
def _nz_count_kernel(X, CNT, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros((), dtype=tl.int32)
    i = pid
    while i < numel:
        offs = i + tl.arange(0, BLOCK_SIZE)
        m = offs < numel
        v = tl.load(X + offs, mask=m)
        acc += tl.sum((v != 0).to(tl.int32))
        i += nprog
    tl.atomic_add(CNT, acc)


@triton.jit
def _nz_gather_kernel(X, OUT, CTR, numel, MULT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    i = pid
    while i < numel:
        offs = i + tl.arange(0, BLOCK_SIZE)
        m = offs < numel
        v = tl.load(X + offs, mask=m)
        nz = (v != 0) & m
        rank = tl.cumsum(nz.to(tl.int32), 0) - 1
        slot = tl.atomic_add(CTR, nz.to(tl.int32), mask=m)
        ok = nz & (slot <= rank)
        tl.store(OUT + slot, v * MULT, mask=ok)
        i += nprog


@triton.jit
def _nz_fill_kernel(OUT, Y, CTR, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    i = pid
    while i < numel:
        offs = i + tl.arange(0, BLOCK_SIZE)
        m = offs < numel
        y = tl.load(Y + offs, mask=m)
        nz = (y != 0) & m
        rank = tl.cumsum(nz.to(tl.int32), 0) - 1
        slot = tl.atomic_add(CTR, nz.to(tl.int32), mask=m)
        ok = nz & (slot <= rank)
        val = tl.load(OUT + slot, mask=ok, other=0.0)
        tl.store(Y + offs, val, mask=ok)
        i += nprog


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = int(x.numel())
        dev = x.device
        f32 = torch.float32
        y = x.to(f32)
        if numel == 0:
            return y.view_as(x)

        BS = 128
        nprog = max(1, min(256, (numel + BS - 1) // BS))

        cnt = torch.zeros(1, dtype=torch.int32, device=dev)
        _nz_count_kernel[(nprog,)](y, cnt, numel, BLOCK_SIZE=BS)

        if int(cnt.item()) == 0:
            return torch.zeros_like(y).view_as(x)

        ctr = torch.zeros(1, dtype=torch.int32, device=dev)
        OUT = torch.empty((numel,), dtype=f32, device=dev)
        _nz_gather_kernel[(nprog,)](y, OUT, ctr, numel, self.multiplier, BLOCK_SIZE=BS)
        _nz_fill_kernel[(nprog,)](OUT, y, ctr, numel, BLOCK_SIZE=BS)
        return y.view_as(x)
