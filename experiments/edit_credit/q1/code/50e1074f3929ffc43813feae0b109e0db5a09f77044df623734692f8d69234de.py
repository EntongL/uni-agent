import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels that exactly mirror  torch.meshgrid([x, y]) + SiLU(x) + SiLU(y)
# for the three (x_ndim, y_ndim) input-shape combinations this operator can see.
# SiLU is the stable form  x * sigmoid(x) == x / (1 + exp(-x)).
# ---------------------------------------------------------------------------


@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


@triton.jit
def _flat_store(ptr, m0, m1, m2, m3, r0, r1, r2, r3, c0, c1, c2, c3, val,
                S0, S1, S2, S3):
    # ptr + (r0*S0 + r1*S1 + r2*S2 + r3*S3) + (c0*c1*c2*c3)
    offs = (r0 * S0 + r1 * S1 + r2 * S2 + r3 * S3) + (c0 * c1 * c2 * c3)
    tl.store(ptr + offs, val,
             mask=(m0 & m1 & m2 & m3) & (c0 & c1 & c2 & c3))


@triton.jit
def _k22_x0(x_ptr, y_ptr, out_ptr,
            X1, Y0, Y1,
            BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    row_ok = offs_m < Y0
    col_ok = offs_n < Y1
    xv = tl.load(x_ptr + offs_n, mask=col_ok, other=0.0)
    yv = tl.load(y_ptr + offs_m, mask=row_ok, other=0.0)
    val = tl.broadcast_to(_silu(xv)[None, :], (BM, BN)) + \
        tl.broadcast_to(_silu(yv)[:, None], (BM, BN))
    _flat_store(out_ptr,
                1, row_ok, 1, 1,
                0, offs_m, 0, 0,
                1, offs_n, 1, 1,
                val,
                1, X1, 1, 1)


@triton.jit
def _k21_y0(x_ptr, y_ptr, out_ptr,
            X0, X1,
            BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    row_ok = offs_m < X0
    col_ok = offs_n < X1
    xv = tl.load(x_ptr + offs_m, mask=row_ok, other=0.0)
    yv = tl.load(y_ptr + offs_n, mask=col_ok, other=0.0)
    val = tl.broadcast_to(_silu(xv)[:, None], (BM, BN)) + \
        tl.broadcast_to(_silu(yv)[None, :], (BM, BN))
    _flat_store(out_ptr,
                1, row_ok, 1, 1,
                0, offs_m, 0, 0,
                1, offs_n, 1, 1,
                val,
                1, X1, 1, 1)


@triton.jit
def _k11(x_ptr, y_ptr, out_ptr, X, Y,
         BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    row_ok = offs_m < Y
    col_ok = offs_n < X
    xv = tl.load(x_ptr + offs_n, mask=col_ok, other=0.0)
    yv = tl.load(y_ptr + offs_m, mask=row_ok, other=0.0)
    val = tl.broadcast_to(_silu(xv)[None, :], (BM, BN)) + \
        tl.broadcast_to(_silu(yv)[:, None], (BM, BN))
    _flat_store(out_ptr,
                1, row_ok, 1, 1,
                0, offs_m, 0, 0,
                1, offs_n, 1, 1,
                val,
                1, X, 1, 1)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        x_nd = x.ndim
        y_nd = y.ndim
        dtype = torch.result_type(x, y)
        x0 = x.shape[0]
        x1 = x.shape[1] if x_nd >= 2 else 1
        y0 = y.shape[0]
        y1 = y.shape[1] if y_nd >= 2 else 1

        if x_nd == 2 and y_nd == 2:
            out = torch.empty((y0, y1), dtype=dtype, device=x.device)
            _k22_x0[(triton.cdiv(y0, 64), triton.cdiv(y1, 64))](
                x, y, out, x1, y0, y1, BM=64, BN=64)
        elif x_nd == 2 and y_nd == 1:
            out = torch.empty((x0, x1), dtype=dtype, device=x.device)
            _k21_y0[(triton.cdiv(x0, 64), triton.cdiv(x1, 64))](
                x, y, out, x0, x1, BM=64, BN=64)
        elif x_nd == 1 and y_nd == 1:
            out = torch.empty((y0, x0), dtype=dtype, device=x.device)
            _k11[(triton.cdiv(y0, 64), triton.cdiv(x0, 64))](
                x, y, out, x0, y0, BM=64, BN=64)
        else:
            raise ValueError("unsupported meshgrid_SiLU input shapes")
        return out
