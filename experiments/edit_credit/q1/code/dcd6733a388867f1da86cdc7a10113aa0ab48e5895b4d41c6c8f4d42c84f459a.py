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
# Canonical two-kernel exact decomposition (all tl.arange bounds constexpr, all
# tensor indexing stride-free, every launch axis <= 65535, per-program live
# memory <= ~64KB so the BiShengIR UB budget is never exceeded, no grid min/max):
#
#   K1  P[b,c,hw] = PReLU(x[b,c,hw], w[c])          elementwise per (b,c)
#        grid (B*C, cdiv(HW, BH))   live [BH]  (HW = H*W contiguous plane per (b,c))
#   K2  out[b,hw] = max_c P[b,c,hw]                  exact max over channels
#        grid (B*HW, )              live [BH]  (scalar c, one HW tile, boundary-masked)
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
def _k2_max_over_c_kernel(p_ptr, out_ptr, C, HW, BH: tl.constexpr):
    pid = tl.program_id(0)

    HWi = tl.cast(HW, tl.int32)
    Ci = tl.cast(C, tl.int32)
    pid32 = tl.cast(pid, tl.int32)
    b = pid32 // HWi
    hw = pid32 - b * HWi

    start = hw // BH
    rem = hw - start * BH
    off = tl.arange(0, BH)
    hw_off = start * BH + off
    wmask = hw_off < HWi

    base = tl.cast(pid, tl.int64) * Ci
    acc = tl.full((BH,), float('-inf'), tl.float32)
    for c in range(0, Ci):
        xv = tl.load(p_ptr + base + tl.cast(c, tl.int64) * HWi + hw_off,
                     mask=wmask, other=float('-inf'))
        acc = tl.maximum(acc, xv)

    sel = off == rem
    val = tl.sum(tl.where(sel, acc, 0.0))
    tl.store(out_ptr + pid, val)


def _launch_prelu_max(x, weight, B, C, H, W):
    HW = H * W
    if B * HW == 0:
        return torch.empty((B, H, W), dtype=x.dtype, device=x.device)

    x2 = x.contiguous()
    w = weight.contiguous()
    BH = max(triton.next_power_of_2(W), 16)

    # K1: per-channel PReLU -> [B, C, HW]
    P = torch.empty((B, C, HW), dtype=x2.dtype, device=x2.device)
    _k1_prelu_kernel[(B * C, triton.cdiv(HW, BH))](x2, w, P, HW, BH=BH, num_warps=4)

    # K2: exact max over channels -> [B, HW]
    y = torch.empty((B, HW), dtype=x2.dtype, device=x2.device)
    _k2_max_over_c_kernel[(B * HW,)](P, y, C, HW, BH=BH, num_warps=4)

    return y.view(B, H, W)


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
