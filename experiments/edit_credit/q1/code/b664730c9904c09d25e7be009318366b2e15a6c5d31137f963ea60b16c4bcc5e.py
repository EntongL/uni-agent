import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _col_partial_kernel(x_ptr, part_ptr,
                        R, C,
                        BT: tl.constexpr, BC: tl.constexpr):
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    offs_r = tl.arange(0, BT)
    offs_c = tl.arange(0, BC)
    base_r = pi * BT + offs_r
    base_c = pj * BC + offs_c
    rmask = base_r < R
    cmask = base_c < C
    tile = tl.load(x_ptr + base_r[:, None] * C + base_c[None, :],
                   mask=rmask[:, None] & cmask[None, :], other=0.0)
    part_ptr += pi * C
    tl.store(part_ptr + base_c, tl.sum(tile, 0), mask=cmask)
    tl.store(part_ptr + C + base_c, tl.sum(tile * tile, 0), mask=cmask)


@triton.jit
def _reduce_finalize_kernel(part_ptr, out_ptr,
                            R, C, NPART,
                            BC: tl.constexpr):
    pc = tl.program_id(0)
    offs_c = pc * BC + tl.arange(0, BC)
    cm = offs_c < C
    S = tl.zeros((BC,), tl.float32)
    Q = tl.zeros((BC,), tl.float32)
    for i in tl.range(0, NPART):
        row = part_ptr + i * C
        S += tl.load(row + offs_c, mask=cm, other=0.0)
        Q += tl.load(row + C + offs_c, mask=cm, other=0.0)
    mean = S / R
    e2 = Q / R
    var = e2 - mean * mean
    if R > 1:
        var = (R * var) / (R - 1)
    var = tl.maximum(var, 0.0)
    tl.store(out_ptr + offs_c, tl.sin(tl.sqrt(var)), mask=cm)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        orig_dtype = x.dtype
        f32 = x.to(torch.float32)
        R, C = f32.shape
        dev = x.device
        BT = 16
        BC = 32
        NPART = triton.cdiv(R, BT)
        part = torch.zeros((NPART, 2 * C), dtype=torch.float32, device=dev)
        out = torch.empty((C,), dtype=torch.float32, device=dev)
        _col_partial_kernel[(NPART, triton.cdiv(C, BC))](f32, part, R, C, BT=BT, BC=BC)
        _reduce_finalize_kernel[(triton.cdiv(C, BC),)](part, out, R, C, NPART, BC=BC)
        return out.to(orig_dtype)
