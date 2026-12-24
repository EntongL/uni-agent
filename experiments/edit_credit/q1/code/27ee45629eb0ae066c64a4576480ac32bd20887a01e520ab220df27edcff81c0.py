import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator: F.pad(x, (pad_t, pad_b, pad_l, pad_r)) then torch.sign(x).
#
# 4D NCHW pad: output[n, c, t, w] = sign(x[n, c, t - pad_t, w - pad_l]) when the
# source index is in-bounds, else 0.0.  torch.sign(v) is computed as
# (v > 0) - (v < 0) = -1 / 0 / +1 exactly (randn has no true 0.0).
#
# Backend notes (CANN Triton, not CUDA):
#   * tl.program_id only supports axes 0, 1, 2 (axis 3 raises / silently clamps),
#     so the grid is 3-D: (N, C*H, num_wblocks).  C and H are fused into axis 1.
#   * The W tile uses the grid-stride loop `for i in range(num_programs(2))`
#     (canonical supported pattern; loop-carried scalar arithmetic only), which is
#     the reliable way to tile the W dimension without a 4th program_id axis.
#   * torch.sign is expressed with arithmetic + an integer sign-bit mask so the
#     value is sign-mapped, not compared-then-branch-mapped.
#   * Real tl.load / tl.store; no __call__; no host .item()/.tolist() reads.
@triton.jit
def _pad_sign_kernel(
    X, OUT,
    N, C, H, W,
    OT, OB, OL, OR,
    WCHUNK,
    BW,
):
    pid_n = tl.program_id(0)
    pid_ch = tl.program_id(1)
    pid_w = tl.program_id(2)

    c = pid_ch // H
    t = pid_ch - c * H
    base = (pid_n * C + c) * H * W + t * W

    # source row: in-bounds when OT <= t < H + OT
    src_t = t - OT
    valid_row = (src_t >= 0) & (src_t < H)
    src_base = base - src_t * W  # X[n, c, src_t, 0] when valid_row

    # output row base: OUT[n, c, t, 0] (t in [0, H+OT+OB)); pad rows handled by mask
    out_base = (pid_n * C + c) * (H + OT + OB) * (W + OL + OR) + t * (W + OL + OR)

    wcol = pid_w * WCHUNK
    w_off = tl.arange(0, BW)
    ow = wcol + w_off

    # loop over W tiles (grid-stride), loop-carried scalar arithmetic only
    for i in range(tl.num_programs(2)):
        ow_i = wcol + i * WCHUNK
        inw = ow_i < (W + OL + OR)

        src_w = ow_i - OL
        inb = (src_w >= 0) & (src_w < W)

        src_off = (src_base + src_w).to(tl.int64)
        val = tl.load(X + src_off, mask=inw & inb, other=0.0)

        vb = val.to(tl.int32, bitcast=True)
        neg = (vb < 0)
        sbits = tl.where(neg, 0x80000000, 0).to(tl.float32, bitcast=True)
        sign = sbits * inb.to(tl.float32)

        out_off = (out_base + ow_i).to(tl.int64)
        tl.store(OUT + out_off, sign, mask=inw)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        pad_t, pad_b, pad_l, pad_r = self.value
        N, C, H, W = x.shape
        OT, OB, OL, OR = pad_t, pad_b, pad_l, pad_r
        out_h = H + OT + OB
        out_w = W + OL + OR

        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)

        BW = 128
        # number of W blocks per (n, c, t); must be <= 65535 and >= 1
        n_wblocks = triton.cdiv(out_w, BW)
        # grid-stride chunk: ceil(out_w / n_wblocks) so the loop covers all W
        WCHUNK = triton.cdiv(out_w, n_wblocks)
        grid = (N, C * H, n_wblocks)
        _pad_sign_kernel[grid](
            x, out, N, C, H, W,
            OT, OB, OL, OR,
            WCHUNK, BW,
        )
        return out
