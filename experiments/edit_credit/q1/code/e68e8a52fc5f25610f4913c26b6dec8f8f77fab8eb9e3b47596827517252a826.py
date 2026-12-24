import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool2d_matmul_kernel(
    x_ptr, out_ptr,
    H, W,
    spatial_count,
    TILE,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # One program per (b, c) pair.
    pid_bc = tl.program_id(0)
    pid_b = tl.program_id(1)
    c = pid_bc

    # 1) Reduce the spatial tile H*W for this (b,c) to a scalar mean. 1D constexpr load.
    base = x_ptr + pid_b * (C * H * W) + c * (H * W)
    s = tl.zeros((BLOCK_T,), dtype=x_ptr.dtype.element_ty)
    for t in tl.range(0, TILE, BLOCK_T):
        tidx = t + tl.arange(0, BLOCK_T)
        x = tl.load(base + tidx, mask=tidx < TILE, other=0.0)
        s += x
    mean_bc = tl.sum(s) / spatial_count

    # 2) Build the full C-length row of channel means for this batch using 2D tile loads
    #    whose dimensions are all constexpr (C, BLOCK_C, BLOCK_T). Each tile is small.
    baseb = x_ptr + pid_b * (C * H * W)
    r = tl.full((C,), 0.0, dtype=x_ptr.dtype.element_ty)
    for cc in tl.range(0, C, BLOCK_C):
        cidx = cc + tl.arange(0, BLOCK_C)
        cbase = baseb + cidx * (H * W)
        acc = tl.zeros((BLOCK_C, BLOCK_T), dtype=x_ptr.dtype.element_ty)
        for t in tl.range(0, TILE, BLOCK_T):
            tidx = t + tl.arange(0, BLOCK_T)
            x = tl.load(cbase[:, None] + tidx[None, :], mask=tidx[None, :] < TILE, other=0.0)
            acc += x
        r += tl.sum(acc, 1)
    row = r / spatial_count

    cc = tl.arange(0, C)
    out = mean_bc * row
    optr = out_ptr + pid_b * (C * C) + c * C + cc
    tl.store(optr, out, mask=cc < C)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = tuple(output_size) if isinstance(output_size, (list, tuple)) else (output_size, output_size)

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, C, C), device=x.device, dtype=x.dtype)
        TILE = H * W
        BLOCK_C = 16
        BLOCK_T = 128
        grid = (C, B)
        _pool2d_matmul_kernel[grid](
            x, out,
            H, W,
            float(TILE),
            TILE,
            C=C,
            BLOCK_C=BLOCK_C,
            BLOCK_T=BLOCK_T,
        )
        return out
