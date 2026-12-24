import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (reproduced exactly, NOT a scalar matmul):
#   x : contiguous float tensor of shape (N, C, H, W) with C == num_parameters
#   P = nn.PReLU(num_parameters=C, init=slope)  -> weight shape (C,)
#   out = torch.where(x > 0, x, P(x))
# Multi-parameter PReLU broadcasts its weight over the CHANNEL dim (dim 1):
#   P(x)[n,c,h,w] = max(0,x) + weight[c]*min(0,x)  ==  weight[c]*x  when x <= 0
# Combined with the outer where(x>0, x, P(x)):
#   out[n,c,h,w] = x               when x > 0
#                = weight[c]*x     when x <= 0
# weight values are read from an identical nn.PReLU module so they bit-match reference.
#
# Perf layout (Ascend/BiSheng UB-safe): memory is contiguous (N, C, HW). We expose a
# 2D program grid = (HWI tiles-per-plane, planes) with planes == N*C and HWI == HW/BLOCK,
# giving total/BLOCK programs (high parallelism). Each program owns one BLOCK-contiguous
# slice of a single (n,c) plane: coalesced contiguous loads/stores, ONE scalar slope
# = Weight[c] per program, and NO per-element div/mod or scalar gather on the hot path.
# BLOCK=1024 fp32 stays comfortably inside the Ascend uniform-data buffer budget.


@triton.jit
def _where_prelu_2d(X, Y, Weight, C, HW, HWI, BLOCK_SIZE: tl.constexpr):
    tp = tl.program_id(0)          # tile index within a plane, in [0, HWI)
    pl = tl.program_id(1)          # plane = n*C + c, in [0, N*C)
    c = pl % C
    slope_c = tl.load(Weight + c)  # scalar for this program
    base = pl * HW + tp * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)   # contiguous BLOCK elems (BLOCK divides HW)
    x = tl.load(X + offs)
    y_neg = slope_c * x
    tl.store(Y + offs, tl.where(x > 0, x, y_neg))


@triton.jit
def _where_prelu_2d_masked(X, Y, Weight, C, HW, HWI_FULL, HW_TOT_ELEMS_PER_PLANE, BLOCK_SIZE: tl.constexpr):
    # Fallback for HW not divisible by a POT block: HWI_FULL in-bounds tiles + masked tail tile.
    tp = tl.program_id(0)
    pl = tl.program_id(1)
    c = pl % C
    slope_c = tl.load(Weight + c)
    plane_base = pl * HW
    if tp < HWI_FULL:
        offs = plane_base + tp * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(X + offs)
        y_neg = slope_c * x
        tl.store(Y + offs, tl.where(x > 0, x, y_neg))
    else:  # single masked tail tile at the plane end
        r0 = HWI_FULL * BLOCK_SIZE
        rel = tl.arange(0, BLOCK_SIZE)
        m = rel < (HW - r0)
        offs = plane_base + r0 + rel
        x = tl.load(X + offs, mask=m, other=0.0)
        y_neg = slope_c * x
        tl.store(Y + offs, tl.where(x > 0, x, y_neg), mask=m)


def _div_block_pow2(HW):
    for b in (4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
        if HW % b == 0:
            return b
    return 1


class ModelNew(nn.Module):
    def __init__(self, num_parameters, slope):
        super().__init__()
        # Identical module -> its PReLU weight bit-matches the reference forward weights.
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=slope)
        self.num_parameters = int(num_parameters)
        self.slope = slope

    def forward(self, x):
        x = x.contiguous()
        shp = x.shape
        C = self.num_parameters
        HW = int(shp[-1]) * int(shp[-2])            # contiguous elems per (n,c) plane
        planes = int(x.numel()) // (C * HW)         # == N*C
        weight = self.prelu.weight.detach().contiguous()
        y = torch.empty_like(x)

        # Prefer a POT BLOCK dividing HW so a flat in-bounds tile path applies; keep UB-safe.
        for cand in (1024, 512, 2048, 4096):
            if HW % cand == 0:
                B = cand
                break
        else:
            B = _div_block_pow2(HW)

        if HW % B == 0:
            HWI = HW // B
            grid = (HWI, planes)
            _where_prelu_2d[grid](x, y, weight, C, HW, HWI, BLOCK_SIZE=B)
        else:
            POT = max(1, B) if (HW % B == 0) else max(1, 1 << (HW.bit_length() - 1))
            HWI_FULL = HW // POT
            HWI_GRID = HWI_FULL + (1 if HWI_FULL * POT < HW else 0)
            grid = (HWI_GRID, planes)
            _where_prelu_2d_masked[grid](x, y, weight, C, HW, HWI_FULL, HW, BLOCK_SIZE=POT)
        return y
