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
# Exact fused computation (PReLU then max over the channel dim).  x[b,c,h,w]
# has a contiguous HW (=H*W) plane per (b,c).  A program owns one (b, h-tile,
# w-tile) HW-tile of one output pixel region and accumulates the running max
# over its assigned channel chunk, so each program holds only ~CHUNK*BLOCK_HW
# values at once (fits comfortably in UB) while still touching every channel
# exactly once -> exact, no scratch, no arange over C, all tl.arange bounds
# constexpr and all tensor indexing stride-free.
#
#   Kernel A: y[b,ht,w] = max over c of PReLU(x[b,c,h,w], w[c])   -> [B,HW]
#   Kernel B: broadcast w[c] -> [C,HW]                            (w param)
# ---------------------------------------------------------------------------


@triton.jit
def _prelu_max_reduce_kernel(x_ptr, w_ptr, y_ptr, C, HW,
                             CHUNK, BLOCK_HW: tl.constexpr):
    pid_bhw = tl.program_id(0)
    c0 = tl.program_id(1)

    HWi = tl.cast(HW, tl.int32)
    b = pid_bhw // HWi
    r = pid_bhw - b * HWi

    # HW = h * W + w  with W == BLOCK_HW  ->  h = r // BLOCK_HW, w = r % BLOCK_HW
    W_ = BLOCK_HW
    h = r // W_
    w = r - h * W_
    base_hw = h * W_ + w

    # x[b, c, h, w] contiguous HW plane per (b,c); channel stride = HW.
    base = tl.cast(b, tl.int64) * tl.cast(C, tl.int64) * HWi + base_hw

    off = tl.arange(0, BLOCK_HW)
    acc = tl.full((BLOCK_HW,), float('-inf'), tl.float32)

    for cc in range(0, CHUNK):
        c = c0 * CHUNK + cc
        xv = tl.load(x_ptr + base + tl.cast(c, tl.int64) * HWi + off)
        pv = tl.where(xv >= 0.0, xv, xv * c)
        acc = tl.maximum(acc, pv)

    tl.store(y_ptr + pid_bhw + off, acc)


@triton.jit
def _w_to_bh_kernel(w_ptr, y_ptr, HW, BLOCK_HW: tl.constexpr):
    c = tl.program_id(0)
    hw = tl.program_id(1)
    base = hw * BLOCK_HW
    w = tl.load(w_ptr + c)
    off = base + tl.arange(0, BLOCK_HW)
    tl.store(y_ptr + (c * HW + off), w)


def _launch_prelu_max(x, weight, y, B, C, H, W):
    HW = H * W
    N = B * HW
    if N == 0:
        return
    x2 = x.contiguous()
    w = weight.contiguous()

    # chunk the channel axis into CHUNK channels per program
    CHUNK = max(1, triton.next_power_of_2(C) // 2)
    CHUNK = max(1, min(CHUNK, C))
    nchunk = (C + CHUNK - 1) // CHUNK

    # per-channel PReLU -> [C, HW]
    w_to_bh = torch.empty((C, HW), dtype=x2.dtype, device=x2.device)
    _w_to_bh_kernel[(C, triton.cdiv(HW, 16))](w, w_to_bh, HW, BLOCK_HW=16, num_warps=1)

    # reduce over channels -> [B, HW]  (grid ~ B*HW*nchunk)
    _prelu_max_reduce_kernel[(B * HW, nchunk)](x2, w_to_bh, y, C, HW, CHUNK,
                                               BLOCK_HW=W, num_warps=4)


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
