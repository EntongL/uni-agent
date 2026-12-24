import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reduce_max_kernel(x_ptr, mx_ptr,
                       B, C, HW, NROW,
                       BLOCK_HW: tl.constexpr):
    # mx shape (B, HW); reduce max over the C channels
    # axis 0: fixed 256 programs looping over c0 in [0,HW)
    # axis 1: b in [0,B)
    b = tl.program_id(1)
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW
    for c0 in tl.range(pid, HW, nprog):
        m = tl.full([BLOCK_HW], float('-inf'), tl.float32)
        for s in range(0, C):
            v = tl.load(x_ptr + (b * C + s) * HW + c0 + offs, mask=mask, other=float('-inf'))
            m = tl.maximum(m, v)
        tl.store(mx_ptr + b * HW + c0 + offs, m, mask=mask)


@triton.jit
def _mul_kernel(x_ptr, mx_ptr, out_ptr,
                B, C, HW, NROW,
                BLOCK_HW: tl.constexpr, scale):
    # out[b,c,h,w] = x[b,c,h,w] * scale * mx[b,h,w]
    # axis 0: fixed 256 programs looping over idx in [0, B*HW)
    # axis 1: c in [0,C)
    c = tl.program_id(1)
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW
    for idx in tl.range(pid, NROW, nprog):
        b = idx // HW
        c0 = idx % HW
        base = (b * C + c) * HW + c0
        x = tl.load(x_ptr + base + offs, mask=mask)
        m = tl.load(mx_ptr + b * HW + c0 + offs, mask=mask)
        r = x * scale * m
        tl.store(out_ptr + base + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        NROW = B * HW
        scale = float(self.scaling_factor)
        mx = torch.empty((B, HW), dtype=x.dtype, device=x.device)
        out = torch.empty_like(x)
        BLOCK_HW = 256
        _reduce_max_kernel[(256, B)](x, mx, B, C, HW, NROW, BLOCK_HW)
        _mul_kernel[(256, C)](x, mx, out, B, C, HW, NROW, BLOCK_HW, scale)
        return out
