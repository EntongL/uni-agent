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
# Single canonical fused reduce over the channel axis (the reduce axis is the
# non-contiguous C; each (b,c) plane is HW = H*W contiguous).  Grid is
# B*HW*(C/CHUNK) ~ 1024 programs (well under the 65535/axis cap); each program
# owns one (b,h,w) pixel region, holds one [BLOCK_HW] block (64KB, fits the
# BiShengIR UB budget) and walks its CHUNK channels, accumulating the exact
# PReLU-then-max.  Every tl.arange bound is a constexpr, all tensor indexing is
# stride-free, there is no grid min/max, and no scratch/combine buffer.
# ---------------------------------------------------------------------------


@triton.jit
def _fused_prelu_max_kernel(x_ptr, w_ptr, y_ptr, C, HW,
                            CHUNK, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)

    HWi = tl.cast(HW, tl.int32)
    Ci = tl.cast(C, tl.int32)
    pid32 = tl.cast(pid, tl.int32)

    # decode pixel region:  pid = bhw * (C/CHUNK) + cc
    nchunk = Ci // CHUNK
    bhw = pid32 // nchunk
    cc = pid32 - bhw * nchunk

    b = bhw // HWi
    r = bhw - b * HWi
    W_ = BLOCK_HW                       # HW-tile width == W
    h = r // W_
    w = r - h * W_
    base_hw = h * W_ + w

    # contiguous HW plane of x[b,c,:]; channel stride = HW
    base = tl.cast(b, tl.int64) * tl.cast(Ci, tl.int64) * HWi + base_hw

    off = tl.arange(0, BLOCK_HW)
    acc = tl.full((BLOCK_HW,), float('-inf'), tl.float32)

    for i in range(0, CHUNK):
        c = cc * CHUNK + i
        xv = tl.load(x_ptr + base + tl.cast(c, tl.int64) * HWi + off)
        pv = tl.where(xv >= 0.0, xv, xv * tl.load(w_ptr + c))
        acc = tl.maximum(acc, pv)

    sel = (off == base_hw)
    val = tl.sum(tl.where(sel, acc, 0.0))
    tl.store(y_ptr + bhw, val)


def _launch_prelu_max(x, weight, B, C, H, W):
    HW = H * W
    N = B * HW
    if N == 0:
        return torch.empty((B, H, W), dtype=x.dtype, device=x.device)

    x2 = x.contiguous()
    w = weight.contiguous()
    y = torch.empty((B, HW), dtype=x2.dtype, device=x2.device)

    # split the C-channel reduce axis into CHUNK contiguous channels/program
    CHUNK = max(1, triton.next_power_of_2(C) // 2)
    nchunk = C // CHUNK
    _fused_prelu_max_kernel[(B * HW * nchunk,)](
        x2, w, y, C, HW, CHUNK, BLOCK_HW=W, num_warps=4)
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
