import torch
import triton
import triton.language as tl


@triton.jit
def _log_kernel(X, Y, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(X + offs, mask=mask)
    tl.store(Y + offs, tl.log(x), mask=mask)


@triton.jit
def _scan_small_kernel(LX, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(LX + offs, mask=mask, other=0.0)
    cs = tl.cumsum(x, 0)
    tl.store(LX + offs, cs, mask=mask)


@triton.jit
def _scan_phase1_kernel(LX, PARTIAL, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(LX + offs, mask=mask, other=0.0)
    cs = tl.cumsum(x, 0)
    tl.store(PARTIAL + pid, tl.sum(x, 0))
    tl.store(LX + offs, cs, mask=mask)


@triton.jit
def _scan_phase2_kernel(PARTIAL, L, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    poffs = tl.arange(0, BLOCK_SIZE)
    pmask = poffs < L
    ps = tl.load(PARTIAL + poffs, mask=pmask, other=0.0)
    ps = tl.cumsum(ps, 0)
    offs = pid * BLOCK_SIZE + poffs
    mask = offs < n
    x = tl.load(L + offs, mask=mask, other=0.0)
    base = tl.load(PARTIAL + pid) - tl.sum(tl.where(poffs < pid, ps, 0.0), 0)
    tl.store(L + offs, x + base, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        lx = torch.empty_like(x)
        _log_kernel[(triton.cdiv(n, 1024),)](x, lx, n, BLOCK_SIZE=1024)
        if n <= 1024:
            _scan_small_kernel[(1,)](lx, n, BLOCK_SIZE=triton.next_power_of_2(max(n, 1)))
        else:
            L = triton.cdiv(n, 1024)
            partial = torch.empty(L, dtype=x.dtype, device=x.device)
            _scan_phase1_kernel[(L,)](lx, partial, n, BLOCK_SIZE=1024)
            _scan_phase2_kernel[(L,)](partial, lx, n, BLOCK_SIZE=triton.next_power_of_2(L))
        return lx
