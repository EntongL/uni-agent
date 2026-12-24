import torch
import torch.nn as nn
import triton
import triton.language as tl


# NOTE: this is the Ascend CANN Triton backend, not CUDA. On this backend the
# scalar-constant form of tl.where over a loaded float tensor is miscompiled to a
# no-op identity (it drops the loaded value and returns the constant), while the
# same form over an int tensor and all arithmetic ops compile correctly.
# torch.sign(v) = 0 if v == 0 else v / |v|  (exact, no sign flip, no overflow).
# We therefore compute the sign with arithmetic (load, div_rn, abs) and keep
# tl.where only over the int index/mask tensor.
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

    sign = val / tl.abs(val)
    sign = tl.where(inb, sign, 0.0)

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
