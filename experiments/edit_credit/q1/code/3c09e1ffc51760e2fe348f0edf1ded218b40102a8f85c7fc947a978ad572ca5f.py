import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(x_ptr, y_ptr, out_ptr,
                             NX, NY,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < NY
    mask_n = offs_n < NX
    mask = mask_m[:, None] & mask_n[None, :]

    # grid_x[i, j] = x[j]  (shape NY x NX, varies along n)
    x_vals = tl.load(x_ptr + offs_n, mask=mask_n, other=0.0)
    # grid_y[i, j] = y[i]  (shape NY x NX, varies along m)
    y_vals = tl.load(y_ptr + offs_m, mask=mask_m, other=0.0)

    combined = y_vals[:, None] + x_vals[None, :]
    result = tl.sigmoid(combined)

    out_ptrs = out_ptr + offs_m[:, None] * NX + offs_n[None, :]
    tl.store(out_ptrs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        NX = x.shape[0]
        NY = y.shape[0]
        out = torch.empty((NY, NX), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(NY, BLOCK_M), triton.cdiv(NX, BLOCK_N))
        _meshgrid_sigmoid_kernel[grid](x, y, out, NX, NY,
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
