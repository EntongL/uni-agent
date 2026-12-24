import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k1(x_ptr, y_ptr, N, NCHUNKS, CS: tl.constexpr):
    offs = tl.arange(0, CS)
    a = tl.zeros((CS,), dtype=tl.float32)
    for start in range(0, NCHUNKS):
        base = start * CS + offs
        mask = base < N
        v = tl.where(mask, tl.load(x_ptr + base, mask=mask), 0.0)
        e = tl.exp(-2.0 * v)
        t = (1.0 - e) / (1.0 + e)
        t = tl.maximum(t, -1.0)
        t = tl.minimum(t, 1.0)
        tl.store(y_ptr + start, tl.min(t))


@triton.jit
def _k2(y_ptr, z_ptr, NCHUNKS, NOUT, CS: tl.constexpr):
    offs = tl.arange(0, CS)
    a = tl.zeros((CS,), dtype=tl.float32)
    for start in range(0, NOUT):
        base = start * CS + offs
        mask = base < NCHUNKS
        v = tl.where(mask, tl.load(y_ptr + base, mask=mask), 0.0)
        tl.store(z_ptr + start, tl.min(v))


@triton.jit
def _k3(z_ptr, o_ptr, NOUT, CS: tl.constexpr):
    offs = tl.arange(0, CS)
    a = tl.zeros((CS,), dtype=tl.float32)
    for start in range(0, 2):
        base = start * CS + offs
        mask = base < NOUT
        v = tl.where(mask, tl.load(z_ptr + base, mask=mask), 0.0)
        tl.store(o_ptr + start, tl.min(v))


@triton.jit
def _k4(o_ptr, out_ptr, CS: tl.constexpr):
    offs = tl.arange(0, CS)
    a = tl.zeros((CS,), dtype=tl.float32)
    for start in range(0, 2):
        base = start * CS + offs
        v = tl.load(o_ptr + base)
        tl.store(out_ptr + start, tl.min(v))


@triton.jit
def _k5(out_ptr, r_ptr, CS: tl.constexpr):
    offs = tl.arange(0, CS)
    a = tl.zeros((CS,), dtype=tl.float32)
    for start in range(0, 2):
        base = start * CS + offs
        v = tl.load(out_ptr + base)
        tl.store(r_ptr + start, tl.min(v))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        dev = x.device
        dt = torch.float32

        CS = 256
        nchunks = (n + CS - 1) // CS
        nout = (nchunks + CS - 1) // CS

        y = torch.empty(nchunks, dtype=dt, device=dev)
        z = torch.empty(nout, dtype=dt, device=dev)
        o = torch.empty(2, dtype=dt, device=dev)
        out = torch.empty(2, dtype=dt, device=dev)
        r = torch.empty(2, dtype=dt, device=dev)

        _k1[(1,)](x, y, n, nchunks, CS=CS)
        _k2[(1,)](y, z, nchunks, nout, CS=CS)
        _k3[(1,)](z, o, nout, CS=CS)
        _k4[(1,)](o, out, CS=CS)
        _k5[(1,)](out, r, CS=CS)
        return r
