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
# Layout insight: x[b,c,h,w] has contiguous HW (=H*W) plane per (b,c).
# Grid = B*HW programs; each program handles one (b,h,w) pixel and reduces
# over the C channels (channel stride = HW, HW contiguous) via tl.maximum.
#
# Weight w[c] (scalar) is fetched with a scalar per-element pointer load
# (scalar c, not tl.arange(0,C)) to keep every tl.arange bound a constexpr.
# The PReLU weight load is cached by the L1/const cache; only HW contiguous
# values are streamed per channel step.  All tensor indexing is stride-free.
# ---------------------------------------------------------------------------


@triton.jit
def _prelu_max_kernel(x_ptr, w_ptr, y_ptr, C, HW, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)

    HWi = tl.cast(HW, tl.int32)
    Ci = tl.cast(C, tl.int32)
    pid32 = tl.cast(pid, tl.int32)
    b = pid32 // HWi
    r = pid32 - b * HWi
    W_ = HWi
    h = r // W_
    w = r - h * W_
    base_hw = h * W_ + w

    base = tl.cast(b, tl.int64) * tl.cast(Ci, tl.int64) * tl.cast(HWi, tl.int64) \
           + (base_hw - base_hw)

    off = tl.arange(0, BLOCK_HW)
    hw_sel = (off == base_hw)

    acc = tl.full((BLOCK_HW,), float('-inf'), tl.float32)

    for c in range(0, Ci):
        wsc = tl.load(w_ptr + c)                       # scalar weight w[c]
        xb = tl.load(x_ptr + base + tl.cast(c, tl.int64) * HWi + off)
        pv = tl.where(xb >= 0.0, xb, xb * wsc)
        acc = tl.maximum(acc, pv)

    val = tl.sum(tl.where(hw_sel, acc, 0.0))
    tl.store(y_ptr + pid, val)


def _launch_prelu_max(x, weight, y, B, C, H, W):
    HW = H * W
    N = B * HW
    if N == 0:
        return
    x2 = x.contiguous()
    w = weight.contiguous()
    HWp = max(HW, 16)
    _prelu_max_kernel[(N,)](x2, w, y, C, HW, BLOCK_HW=HWp, num_warps=4)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super(ModelNew, self).__init__()
        self.weight = nn.Parameter(torch.ones(num_parameters, dtype=torch.float32))

    def forward(self, x):
        weight = self.weight.to(x.dtype)
        if x.dim() != 4:
            x = x.reshape(1, 1, *x.shape)
        B, C, H, W = x.shape
        y = torch.empty((B, H, W), dtype=x.dtype, device=x.device)
        if x.numel() == 0 or y.numel() == 0:
            return y
        _launch_prelu_max(x, weight, y, B, C, H, W)
        return y
