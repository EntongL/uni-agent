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
# Perf: memory is contiguous (N, C, H, W). Each Triton program owns one contiguous (n,c)
# plane of HW elems (fully coalesced loads/stores), reads scalar slope = Weight[c] once,
# and loops contiguous BLOCK tiles of that plane. No per-element div/mod / scalar gathers.


@triton.jit
def _where_prelu_planes(X, Y, Weight, C, HW, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)              # plane = n*C + c, in [0, N*C)
    n = pid // C
    c = pid - n * C                     # == pid % C
    slope_c = tl.load(Weight + c)       # scalar for this whole plane
    base = pid * HW
    HWI = HW // BLOCK_SIZE              # BLOCK divides HW on the fast path
    ar = tl.arange(0, BLOCK_SIZE)
    for t in tl.range(0, HWI):
        offs = base + t * BLOCK_SIZE + ar
        x = tl.load(X + offs)           # contiguous, in-bounds
        y_neg = slope_c * x
        tl.store(Y + offs, tl.where(x > 0, x, y_neg))


@triton.jit
def _where_prelu_planes_masked(X, Y, Weight, C, HW, HWI_FULL, BLOCK_SIZE: tl.constexpr):
    # General contiguous-plane path when BLOCK does not divide HW: loop full tiles + masked tail.
    pid = tl.program_id(0)
    c = pid % C
    slope_c = tl.load(Weight + c)
    base = pid * HW
    ar = tl.arange(0, BLOCK_SIZE)
    for t in tl.range(0, HWI_FULL):
        offs = base + t * BLOCK_SIZE + ar
        x = tl.load(X + offs)
        y_neg = slope_c * x
        tl.store(Y + offs, tl.where(x > 0, x, y_neg))
    tail = HWI_FULL * BLOCK_SIZE + ar   # remaining (< BLOCK) contiguous elems
    m = tail < HW
    offs = base + tail
    x = tl.load(X + offs, mask=m, other=0.0)
    y_neg = slope_c * x
    tl.store(Y + offs, tl.where(x > 0, x, y_neg), mask=m)


def _largest_divisor_block(HW, cap=8192):
    for b in (cap, 4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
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
        HW = int(shp[-1]) * int(shp[-2])           # contiguous elems per (n,c) plane
        planes = int(x.numel()) // (C * HW)        # == N*C
        weight = self.prelu.weight.detach().contiguous()
        y = torch.empty_like(x)

        B = 8192 if (HW % 8192 == 0) else _largest_divisor_block(HW)
        HWI = HW // B
        full_tiles_exact = (HW == HWI * B)

        if full_tiles_exact:
            grid = (planes,)
            _where_prelu_planes[grid](x, y, weight, C, HW, BLOCK_SIZE=B)
        else:
            # HW not a multiple of a power-of-2 BLOCK: use masked-tail kernel with a POT block.
            POT = max(1, 1 << (HW.bit_length() - 1))     # largest POT <= HW
            HWI_FULL = HW // POT
            grid = (planes,)
            _where_prelu_planes_masked[grid](x, y, weight, C, HW, HWI_FULL, BLOCK_SIZE=POT)
        return y
