import torch
import torch.nn as nn
import triton
import triton.language as tl


# sign via IEEE-754 sign bit, computed entirely in the integer domain so that no
# scalar-constant tl.where is ever applied to a loaded float tensor (which this
# CANN Triton backend miscompiles to a no-op identity).  Only int-tensor tl.where
# (proven safe) is used, then the float bits are reconstructed and cast back.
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

    vb = val.to(tl.int32, bitcast=True)
    sign_i = tl.where(vb < 0, 0x80000000, 0)
    sign_i = tl.where(inb, sign_i, 0)
    sign = sign_i.to(tl.float32, bitcast=True)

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
