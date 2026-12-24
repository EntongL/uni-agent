import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _argmin_p2(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    denom = tl.sum(x * x, axis=0)
    denom = tl.where(denom > 0.0, denom, 1.0)
    val = x * x / denom
    val = tl.where(mask, val, float("inf"))
    mn = tl.min(val, axis=0)
    eq = (val == mn) & mask
    idx = tl.where(eq, offs, BLOCK_SIZE)
    tl.store(out_ptr + row, tl.min(idx, axis=0))


@triton.jit
def _argmin_p3(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = x * x
    x3 = x2 * x
    denom = tl.sum(x3, axis=0)
    denom = tl.where(denom > 0.0, denom, 1.0)
    val = x3 / denom
    val = tl.where(mask, val, float("inf"))
    mn = tl.min(val, axis=0)
    eq = (val == mn) & mask
    idx = tl.where(eq, offs, BLOCK_SIZE)
    tl.store(out_ptr + row, tl.min(idx, axis=0))


@triton.jit
def _argmin_p4(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = x * x
    x4 = x2 * x2
    denom = tl.sum(x4, axis=0)
    denom = tl.where(denom > 0.0, denom, 1.0)
    val = x4 / denom
    val = tl.where(mask, val, float("inf"))
    mn = tl.min(val, axis=0)
    eq = (val == mn) & mask
    idx = tl.where(eq, offs, BLOCK_SIZE)
    tl.store(out_ptr + row, tl.min(idx, axis=0))


@triton.jit
def _argmin_pgen(x_ptr, out_ptr, N, P, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    xp = tl.full((BLOCK_SIZE,), 1.0, tl.float32)
    for _ in range(P):
        xp = xp * x
    denom = tl.sum(xp, axis=0)
    denom = tl.where(denom > 0.0, denom, 1.0)
    val = xp / denom
    val = tl.where(mask, val, float("inf"))
    mn = tl.min(val, axis=0)
    eq = (val == mn) & mask
    idx = tl.where(eq, offs, BLOCK_SIZE)
    tl.store(out_ptr + row, tl.min(idx, axis=0))


@triton.jit
def _argmin_pfloat(x_ptr, out_ptr, N, p, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    p32 = tl.cast(p, tl.float32)
    ap = tl.abs(x)
    xp = tl.where(ap > 0.0, tl.exp(p32 * tl.log(ap)), 0.0)
    denom = tl.sum(xp, axis=0)
    denom = tl.where(denom > 0.0, denom, 1.0)
    val = xp / denom
    val = tl.where(mask, val, float("inf"))
    mn = tl.min(val, axis=0)
    eq = (val == mn) & mask
    idx = tl.where(eq, offs, BLOCK_SIZE)
    tl.store(out_ptr + row, tl.min(idx, axis=0))


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty(M, dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        p = self.p
        pi = int(p) if float(p).is_integer() else None
        if pi == 2:
            _argmin_p2[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        elif pi == 3:
            _argmin_p3[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        elif pi == 4:
            _argmin_p4[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        elif pi is not None and pi >= 1 and pi <= 16:
            _argmin_pgen[(M,)](x, out, N, pi, BLOCK_SIZE=BLOCK_SIZE)
        else:
            _argmin_pfloat[(M,)](x, out, N, float(p), BLOCK_SIZE=BLOCK_SIZE)
        return out
