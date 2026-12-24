import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Operator (reference Model):
#   x_max = torch.max(x, dim=1, keepdim=True)   # [N,1,HW], max over HW (dim=1)
#   y     = x * scaling_factor * x_max          # broadcast [N,1,HW] over C
#
# x is contiguous [N, C, H, W]; HW is the contiguous inner axis, so each (n,c)
# "row" of HW contiguous elements reduces to one scalar. HW-tile (16384 fp32 =
# 2^16 bits) loops over the row -- small local buffer, NPU-UB friendly.
# ----------------------------------------------------------------------------
@triton.jit
def _row_max_kernel(x_ptr, xmax_ptr, C, HW, BLOCK: tl.constexpr):
    row = tl.program_id(0)               # n*C + c, contiguous HW
    base = x_ptr + row * HW
    m = tl.full((), float("-inf"), tl.float32)
    for s in tl.range(0, HW, BLOCK):
        offs = s + tl.arange(0, BLOCK)
        mask = offs < HW
        v = tl.load(base + offs, mask=mask, other=float("-inf"))
        m = tl.maximum(m, tl.max(v, 0))
    n = row // C
    c = row % C
    tl.store(xmax_ptr + n * HW + c, m)   # [N,1,HW]


@triton.jit
def _scale_mul_kernel(x_ptr, xmax_ptr, y_ptr, C, HW, SF, BLOCK: tl.constexpr):
    row = tl.program_id(0)               # n*C + c
    base = x_ptr + row * HW
    n = row // C
    c = row % C
    mx = tl.load(xmax_ptr + n * HW + c)
    for s in tl.range(0, HW, BLOCK):
        offs = s + tl.arange(0, BLOCK)
        mask = offs < HW
        v = tl.load(base + offs, mask=mask)
        tl.store(y_ptr + row * HW + offs, v * SF * mx, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims=1, scaling_factor=0.5):
        super().__init__()
        self.dims = dims
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        dev = x.device
        dtype = x.dtype

        y = torch.empty_like(x)
        x_max = torch.empty((N, 1, HW), device=dev, dtype=dtype)
        SF = float(self.scaling_factor)

        # 48 programs (N*C); each loops HW/16384 = 4 times. HW-tile 2^16 bits.
        BLOCK = 16384
        _row_max_kernel[(N * C,)](x, x_max, C, HW, BLOCK=BLOCK)
        _scale_mul_kernel[(N * C,)](x, x_max, y, C, HW, SF, BLOCK=BLOCK)
        return y
