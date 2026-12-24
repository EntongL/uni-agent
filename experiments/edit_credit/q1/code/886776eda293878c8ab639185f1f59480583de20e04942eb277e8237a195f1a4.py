import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_kernel(src_ptr, dst_ptr, R, C, BR: tl.constexpr, BC: tl.constexpr):
    # src row-major (R,C) stride C ; dst col-major (R,C) stride R  -> dst[r,c] = src[r,c]
    pc = tl.program_id(0)
    pr = tl.program_id(1)
    offs_r = pr * BR + tl.arange(0, BR)
    offs_c = pc * BC + tl.arange(0, BC)
    rm = offs_r < R
    cm = offs_c < C
    m = rm[:, None] & cm[None, :]
    vals = tl.load(src_ptr + offs_r[:, None] * C + offs_c[None, :], mask=m, other=0.0)
    tl.store(dst_ptr + offs_r[:, None] * C + offs_c[None, :], vals, mask=m)


@triton.jit
def _col_sum_kernel(xt_ptr, sum_ptr, sq_ptr,
                    R, C, BR: tl.constexpr, BC: tl.constexpr):
    # xt col-major (R,C) stride R : xt[r,c] at r*C + c
    pc = tl.program_id(0)
    pr = tl.program_id(1)
    offs_c = pc * BC + tl.arange(0, BC)
    offs_r = pr * BR + tl.arange(0, BR)
    cm = offs_c < C
    rm = offs_r < R
    m = cm[None, :] & rm[:, None]
    base = xt_ptr + offs_r[:, None] * C + offs_c[None, :]
    vals = tl.load(base, mask=m, other=0.0).to(tl.float32)
    tl.atomic_add(sum_ptr + offs_c, tl.sum(vals, 0), mask=cm)
    tl.atomic_add(sq_ptr + offs_c, tl.sum(vals * vals, 0), mask=cm)


@triton.jit
def _row_sum_kernel(x_ptr, sum_ptr, sq_ptr,
                    R, C, BR: tl.constexpr, BC: tl.constexpr):
    # x row-major (R,C) stride C : x[r,c] at r*C + c
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    offs_c = pc * BC + tl.arange(0, BC)
    offs_r = pr * BR + tl.arange(0, BR)
    cm = offs_c < C
    rm = offs_r < R
    m = rm[:, None] & cm[None, :]
    base = x_ptr + offs_r[:, None] * C + offs_c[None, :]
    vals = tl.load(base, mask=m, other=0.0).to(tl.float32)
    tl.atomic_add(sum_ptr + offs_r, tl.sum(vals, 1), mask=rm)
    tl.atomic_add(sq_ptr + offs_r, tl.sum(vals * vals, 1), mask=rm)


@triton.jit
def _finalize_kernel(sum_ptr, sq_ptr, out_ptr, N, D, BC: tl.constexpr):
    # output element i = sin( sqrt( max(0, E2 - mean^2) * D/(D-1)) )
    pi = tl.program_id(0)
    offs = pi * BC + tl.arange(0, BC)
    m = offs < N
    s = tl.load(sum_ptr + offs, mask=m, other=0.0)
    sq = tl.load(sq_ptr + offs, mask=m, other=0.0)
    mean = s / D
    E2 = sq / D
    var = E2 - mean * mean
    if D > 1:
        var = (D * var) / (D - 1)
    var = tl.maximum(var, 0.0)
    st = tl.sqrt(var)
    tl.store(out_ptr + offs, tl.sin(st), mask=m)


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
        BR = 16
        BC = 16

        if dim == 0:
            # reduce along rows (R); output length C. build col-major copy so tiles align.
            xt = torch.empty((R, C), dtype=torch.float32, device=dev)
            grid_t = (triton.cdiv(C, BC), triton.cdiv(R, BR))
            _transpose_kernel[grid_t](f32, xt, R, C, BR=BR, BC=BC)
            sum_b = torch.zeros((C,), dtype=torch.float32, device=dev)
            sq_b = torch.zeros((C,), dtype=torch.float32, device=dev)
            out = torch.empty((C,), dtype=torch.float32, device=dev)
            grid_s = (triton.cdiv(C, BC), triton.cdiv(R, BR))
            _col_sum_kernel[grid_s](xt, sum_b, sq_b, R, C, BR=BR, BC=BC)
            _finalize_kernel[(triton.cdiv(C, BC),)](sum_b, sq_b, out, C, R, BC=BC)
            return out.to(orig_dtype)

        # dim == 1: reduce along cols (C); output length R; x row-major direct.
        sum_b = torch.zeros((R,), dtype=torch.float32, device=dev)
        sq_b = torch.zeros((R,), dtype=torch.float32, device=dev)
        out = torch.empty((R,), dtype=torch.float32, device=dev)
        grid_s = (triton.cdiv(R, BR), triton.cdiv(C, BC))
        _row_sum_kernel[grid_s](f32, sum_b, sq_b, R, C, BR=BR, BC=BC)
        _finalize_kernel[(triton.cdiv(R, BC),)](sum_b, sq_b, out, R, C, BC=BC)
        return out.to(orig_dtype)
