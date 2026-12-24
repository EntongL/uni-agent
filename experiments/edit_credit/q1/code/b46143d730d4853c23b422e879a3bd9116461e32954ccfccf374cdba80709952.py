import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference):
#   x   : [B, C, H, W] contiguous float32
#   y   = x where x >= 0 else x * w[c]            (PReLU, per-channel weight w[c])
#   out = max over c of y                          -> [B, H, W]
#
# Exact fused Triton operator.  x[b,c,hw] has a contiguous HW (=H*W) plane per
# (b,c); the reduce axis C is non-contiguous, so every exact layout must reduce
# along C.  The BiShengIR UB budget is cleared by BH=16 (64KB live), so both
# kernels tile HW into BH=16 elements and carry exactly one [BH] live block:
#
#   K1  P[b,c,hw] = PReLU(x[b,c,hw], w[c])         grid (B*C, cdiv(HW,16))  [BH=16]
#   K2  out[b,hw] = max_c P[b,c,hw]                grid (B*C, cdiv(HW,16))  [BH=16]
#        each program owns one (b,c) HW-tile, walks the C channels, and stores
#        the running max into out[b, hw-tile]; the C partials combine by max.
#
# Every tl.arange bound is a constexpr, all tensor indexing is stride-free, no
# grid min/max, and the only live register per program is one BH=16 block.
# ---------------------------------------------------------------------------


@triton.jit
def _k1_prelu_kernel(x_ptr, w_ptr, p_ptr, HW, BH: tl.constexpr):
    bc = tl.program_id(0)
    hwg = tl.program_id(1)

    HWi = tl.cast(HW, tl.int32)
    bc32 = tl.cast(bc, tl.int32)
    c = bc32 % HWi                       # channel index for this (b,c) row
    b = bc32 // HWi

    start = tl.cast(hwg, tl.int32) * BH
    off = start + tl.arange(0, BH)
    wmask = off < HWi

    base = tl.cast(bc, tl.int64) * HWi
    xv = tl.load(x_ptr + base + off, mask=wmask, other=0.0)
    pv = tl.where(xv >= 0.0, xv, xv * tl.load(w_ptr + c))
    tl.store(p_ptr + base + off, pv, mask=wmask)


@triton.jit
def _k2_combine_kernel(p_ptr, out_ptr, C, HW, BH: tl.constexpr):
    bc = tl.program_id(0)
    hwg = tl.program_id(1)

    HWi = tl.cast(HW, tl.int32)
    bc32 = tl.cast(bc, tl.int32)
    c = bc32 % HWi                       # channel index for this (b,c) row
    b = bc32 // HWi

    start = tl.cast(hwg, tl.int32) * BH
    off = start + tl.arange(0, BH)
    wmask = off < HWi

    base = tl.cast(bc, tl.int64) * HWi + start
    acc = tl.full((BH,), float('-inf'), tl.float32)
    for cc in range(0, C):
        xv = tl.load(p_ptr + tl.cast(b, tl.int64) * tl.cast(C, tl.int64) * HWi
                     + tl.cast(cc, tl.int64) * HWi + start + off,
                     mask=wmask, other=float('-inf'))
        acc = tl.maximum(acc, xv)

    # combine the C partial maxes for this HW-tile; first writer is the seed.
    is_first = (c == 0)
    seed = tl.load(out_ptr + base + off, mask=wmask, other=float('-inf'))
    outv = tl.where(is_first, acc, tl.maximum(seed, acc))
    tl.store(out_ptr + base + off, outv, mask=wmask)


def _launch_prelu_max(x, weight, B, C, H, W):
    HW = H * W
    if B * HW == 0:
        return torch.empty((B, H, W), dtype=x.dtype, device=x.device)

    x2 = x.contiguous()
    w = weight.contiguous()
    P = torch.empty((B, C, HW), dtype=x2.dtype, device=x2.device)
    out = torch.empty((B, HW), dtype=x2.dtype, device=x2.device)

    # K1: per-channel PReLU -> [B, C, HW]   (BH=16 clears the UB budget)
    _k1_prelu_kernel[(B * C, triton.cdiv(HW, 16))](x2, w, P, HW, BH=16, num_warps=4)

    # K2: max over the C channels, one [BH=16] live block per program -> [B,HW]
    _k2_combine_kernel[(B * C, triton.cdiv(HW, 16))](P, out, C, HW, BH=16, num_warps=4)
    return out.view(B, H, W)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super(ModelNew, self).__init__()
        self.weight = nn.Parameter(torch.ones(num_parameters, dtype=torch.float32))

    def forward(self, x):
        weight = self.weight.to(x.dtype)
        if x.dim() != 4:
            x = x.reshape(1, 1, *x.shape)
        B, C, H, W = x.shape
        if x.numel() == 0:
            return torch.empty((B, H, W), dtype=x.dtype, device=x.device)
        return _launch_prelu_max(x, weight, B, C, H, W)
