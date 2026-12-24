import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Kernel 1: row-wise max reduction over the contiguous inner (HW) axis.
#   x is a row-major [N, C, H, W] tensor. For each (n, c) "row" (a contiguous
#   span of HW elements) compute the max and store it to x_max[n, c].
#   Each program owns one row; rows are distributed across programs and a
#   program loops over tiles of its row until the whole row is reduced.
# ----------------------------------------------------------------------------
@triton.jit
def _row_max_kernel(x_ptr, xmax_ptr, HW, R, N, C, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    n = row // C
    c = row % C

    row_base = x_ptr + row * HW
    m = tl.full((1,), float("-inf"), tl.float32)
    for start in tl.range(0, HW, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < HW
        vals = tl.load(row_base + offs, mask=mask)
        m = tl.maximum(m, tl.max(vals))
    out_base = xmax_ptr + n * (C * R) + c * R
    tl.store(out_base, m)


# ----------------------------------------------------------------------------
# Kernel 2: y[n, c, r] = x[n, c, r] * scaling_factor * x_max[n, c]
#   Each program handles one (n, c) row and loops over HW tiles.
# ----------------------------------------------------------------------------
@triton.jit
def _scale_mul_kernel(x_ptr, xmax_ptr, y_ptr, HW, R, N, C, SF,
                      BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    n = row // C
    c = row % C

    x_base = x_ptr + row * HW
    y_base = y_ptr + row * HW
    xmax = tl.load(xmax_ptr + n * (C * R) + c * R)

    for start in tl.range(0, HW, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < HW
        vals = tl.load(x_base + offs, mask=mask)
        res = vals * SF * xmax
        tl.store(y_base + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.dims = dims
        self.scaling_factor = float(scaling_factor)

    def forward(self, x):
        dims = self.dims
        scaling_factor = self.scaling_factor

        if dims == 1 and x.dim() == 4:
            N, C, H, W = x.shape
            HW = H * W
            R = HW
            SF = scaling_factor
        else:
            # Fallback: reduce the trailing contiguous axis.
            x = x.contiguous()
            C = x.shape[-2]
            R = x.shape[-1]
            N = x.numel() // (C * R)
            HW = R
            SF = scaling_factor

        BLOCK_SIZE = 1024
        x_max = torch.empty((N, C, R), device=x.device, dtype=x.dtype)
        y = torch.empty_like(x)

        _row_max_kernel[(N * C,)](x, x_max, HW, R, N, C, BLOCK_SIZE=BLOCK_SIZE)
        _scale_mul_kernel[(N * C,)](x, x_max, y, HW, R, N, C, SF,
                                    BLOCK_SIZE=BLOCK_SIZE)
        return y
