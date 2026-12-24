import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_col_kernel(
    x_ptr, out_ptr,
    R, C,
    BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    colmask = offs_c < C
    xcol = x_ptr + offs_c[None, :] * R + tl.arange(0, BLOCK_R)[:, None]
    mean = tl.zeros((BLOCK_C,), tl.float32)
    for r0 in range(0, R, BLOCK_R):
        offs_r = r0 + tl.arange(0, BLOCK_R)
        rmask = (offs_r < R)[:, None] & colmask[None, :]
        vals = tl.load(xcol + offs_r[:, None], mask=rmask, other=0.0).to(tl.float32)
        mean += tl.sum(vals, 0)
    mean = mean / R

    m2 = tl.zeros((BLOCK_C,), tl.float32)
    for r0 in range(0, R, BLOCK_R):
        offs_r = r0 + tl.arange(0, BLOCK_R)
        rmask = (offs_r < R)[:, None] & colmask[None, :]
        vals = tl.load(xcol + offs_r[:, None], mask=rmask, other=0.0).to(tl.float32)
        dv = vals - mean[None, :]
        m2 += tl.sum(dv * dv, 0)
    var = m2 / (R - 1)
    s = tl.sqrt(var)
    tl.store(out_ptr + offs_c, tl.sin(s), mask=colmask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        orig_dtype = x.dtype
        f32 = x.to(torch.float32)
        R, C = f32.shape

        if dim == 0:
            out = torch.empty((C,), dtype=torch.float32, device=x.device)
            BLOCK_C = 64
            BLOCK_R = 32
            grid = (triton.cdiv(C, BLOCK_C),)
            _std_sin_col_kernel[grid](f32, out, R, C, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
            return out.to(orig_dtype)

        # generic row-wise fallback: each program handles one row across all cols
        # flatten to 2D with leading rows
        f = f32.reshape(-1, C)
        nr = f.shape[0]
        out = torch.empty((nr,), dtype=torch.float32, device=x.device)
        BLOCK_R = 32
        BLOCK_C = 64

        @triton.jit
        def _row_kernel(f_ptr, o_ptr, nr, C, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
            r = tl.program_id(0)
            offs_r = r * BLOCK_R + tl.arange(0, BLOCK_R)
            rmask = offs_r < nr
            mean = tl.zeros((BLOCK_R,), tl.float32)
            for c0 in range(0, C, BLOCK_C):
                offs_c = c0 + tl.arange(0, BLOCK_C)
                cmask = offs_c < C
                m = rmask[:, None] & cmask[None, :]
                vals = tl.load(f_ptr + offs_r[:, None] * C + offs_c[None, :], mask=m, other=0.0).to(tl.float32)
                mean += tl.sum(vals, 1)
            mean = mean / C
            m2 = tl.zeros((BLOCK_R,), tl.float32)
            for c0 in range(0, C, BLOCK_C):
                offs_c = c0 + tl.arange(0, BLOCK_C)
                cmask = offs_c < C
                m = rmask[:, None] & cmask[None, :]
                vals = tl.load(f_ptr + offs_r[:, None] * C + offs_c[None, :], mask=m, other=0.0).to(tl.float32)
                dv = vals - mean[:, None]
                m2 += tl.sum(dv * dv, 1)
            var = m2 / (C - 1)
            s = tl.sqrt(var)
            tl.store(o_ptr + offs_r, tl.sin(s), mask=rmask)

        grid = (triton.cdiv(nr, BLOCK_R),)
        _row_kernel[grid](f, out, nr, C, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return out.to(orig_dtype)
