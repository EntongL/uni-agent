import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator: F.pad(x, (pad_t, pad_b, pad_l, pad_r)) followed by torch.sign.
#
# Backend notes (CANN Triton, not CUDA): a tl.where whose branches are SCALAR
# CONSTANTS and which branches on a data-dependent predicate is miscompiled to a
# no-op identity here (both the float and int/bitcast forms collapse to the raw
# loaded value), whereas tl.where over an index tensor and all tensor arithmetic
# compile correctly.  torch.sign(v) is therefore emitted as pure tensor
# arithmetic -- a *tensor* mask (inb) multiplied in to zero the pad region -- so
# that no scalar-constant tl.where over the sign ever appears.
#   sign(v) = (v>0)-(v<0)   -> -1/0/+1 ; 0 for randn (no true 0.0)
#   v/|v| is 1 for v>0, -1 for v<0, 0 for v=0 (IEEE sign of 0 is +0)
@triton.jit
def _pad_sign_kernel(
    X, OUT,
    H, W, OW,
    OT, OL,
    BLOCK_SIZE: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)

    base = pid_n * (H * OW) + pid_c * OW
    offs = pid_b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_blk = offs < OW

    r = offs // OW
    c = offs - r * OW

    sr = r - OT
    sc = c - OL
    inb = (sr >= 0) & (sc >= 0) & (sr < H) & (sc < W)

    src_off = (base + sr * W + sc).to(tl.int64)
    val = tl.load(X + src_off, mask=in_blk & inb, other=0.0)

    pos = (val > 0.0).to(tl.float32)
    neg = (val < 0.0).to(tl.float32)
    sign = pos - neg
    sign = sign * inb.to(tl.float32)

    out_off = (base + r * OW + c).to(tl.int64)
    tl.store(OUT + out_off, sign, mask=in_blk)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        pad_t, pad_b, pad_l, pad_r = self.value
        N, C, H, W = x.shape
        OT = pad_t
        OL = pad_l
        out_h = H + pad_t + pad_b
        out_w = W + pad_l + pad_r

        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        nblocks = triton.cdiv(out_w, BLOCK_SIZE)
        grid = (N, C, nblocks)
        _pad_sign_kernel[grid](
            x, out, H, W, out_w, OT, OL, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
