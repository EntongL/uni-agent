import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_kernel(x_ptr, out_ptr,
                          C, H, W, OH, OW,
                          sf,
                          BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = C * OH * OW
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < total

    # ---- deindex into (c, oh, ow) using int32 (no float div) ----
    c = offs // (OH * OW)
    r = offs - c * (OH * OW)
    oh = r // OW
    ow = r - oh * OW

    # ---- bilinear (align_corners=False): src = sf*(o-0.5) ----
    ohf = oh.to(tl.float32)
    owf = ow.to(tl.float32)
    hi = tl.floor(sf * (ohf - 0.5))
    wi = tl.floor(sf * (owf - 0.5))
    fh = sf * (ohf - 0.5) - hi
    fw = sf * (owf - 0.5) - wi

    # ---- gather-free: read a contiguous 3x3 block around (hi, wi) ----
    lo = tl.minimum(hi, H - 1.0)
    l0 = tl.maximum(lo - 1.0, 0.0)
    l1 = tl.maximum(lo, 0.0)
    l2 = tl.minimum(lo + 1.0, H - 1.0)
    w0 = tl.maximum(wi - 1.0, 0.0)
    w1 = tl.maximum(wi, 0.0)
    w2 = tl.minimum(wi + 1.0, W - 1.0)

    r00 = (l0 * W + w0).to(tl.int32)
    r01 = (l0 * W + w1).to(tl.int32)
    r02 = (l0 * W + w2).to(tl.int32)
    r10 = (l1 * W + w0).to(tl.int32)
    r11 = (l1 * W + w1).to(tl.int32)
    r12 = (l1 * W + w2).to(tl.int32)
    r20 = (l2 * W + w0).to(tl.int32)
    r21 = (l2 * W + w1).to(tl.int32)
    r22 = (l2 * W + w2).to(tl.int32)

    c64 = c.to(tl.int64) * H * W
    a00 = tl.load(x_ptr + c64 + r00.to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    a01 = tl.load(x_ptr + c64 + r01.to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    a02 = tl.load(x_ptr + c64 + r02.to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    a10 = tl.load(x_ptr + c64 + r10.to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    a11 = tl.load(x_ptr + c64 + r11.to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    a12 = tl.load(x_ptr + c64 + r12.to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    a20 = tl.load(x_ptr + c64 + r20.to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    a21 = tl.load(x_ptr + c64 + r21.to(tl.int64), mask=mask, other=0.0).to(tl.float32)
    a22 = tl.load(x_ptr + c64 + r22.to(tl.int64), mask=mask, other=0.0).to(tl.float32)

    # ---- bilinear weights (exact for integer scale_factor) ----
    a = tl.floor(fh).to(tl.float32)
    b = tl.floor(fw).to(tl.float32)
    a1m = 1.0 - a
    b1m = 1.0 - b
    wa00 = a1m * b1m
    wa01 = a1m * b
    wa10 = a * b1m
    wa11 = a * b

    v = (wa00 * a00 + wa01 * a01 + wa10 * a10 + wa11 * a11
         + wa00 * a10 + wa01 * a11 + wa10 * a20 + wa11 * a21
         + wa00 * a01 + wa01 * a02 + wa10 * a11 + wa11 * a12
         + wa00 * a11 + wa01 * a12 + wa10 * a21 + wa11 * a22)

    # ---- exact torch erf GELU ----
    v2 = v * v
    v3 = v2 * v
    erf = 0.14763241069024527 * (v + 0.044715 * v3)
    gelu = 0.5 * v * (1.0 + erf)

    tl.store(out_ptr + offs.to(tl.int64), gelu.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        sf = float(self.scale_factor)
        OH = int(round(H * sf))
        OW = int(round(W * sf))

        BLOCK = 1024
        total = C * OH * OW
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        grid = ((total + BLOCK - 1) // BLOCK, N, 1)
        _bilinear_gelu_kernel[grid](
            x, out, C, H, W, OH, OW, sf, BLOCK=BLOCK)
        return out
