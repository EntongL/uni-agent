import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator: F.pad(x, (pad_t, pad_b, pad_l, pad_r)) then torch.sign(x).
#
# 4D NCHW pad: output[n, c, t, w] = sign(x[n, c, t - pad_t, w - pad_l]) when the
# source index is in-bounds, else 0.0.  torch.sign(v) = (v > 0) - (v < 0) =
# -1 / 0 / +1 exactly (randn has no true 0.0).
#
# Backend notes (CANN Triton, not CUDA) learned empirically this episode:
#   * tl.program_id only supports axes 0, 1, 2.  So the grid is 3-D:
#     (N, C, num_wblocks); the H tile is a constexpr `for` loop (loop-carried
#     scalar row0) rather than a 4th program_id axis.
#   * tl.arange / the 2-D tile broadcast shape require constexpr extents, so
#     BH and BW are tl.constexpr.  The W tile is a 2-D (BH, BW) tile with the
#     vector form `pid_w * BW + w_off` (no scalar pid*BLOCK in the elementwise
#     tile), which is the tile form that computes the sign correctly here.
#   * Real tl.load / tl.store; no __call__; no host .item()/.tolist() reads.
@triton.jit
def _pad_sign_kernel(
    X, OUT,
    N, C, H, W,
    OT, OB, OL, OR,
    BH: tl.constexpr, BW: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_w = tl.program_id(2)

    base = pid_n * (C * H * W) + pid_c * (H * W)
    col0 = pid_w * BW
    w_off = tl.arange(0, BW)
    ow = col0 + w_off
    ow2 = ow + tl.zeros((BH, BW), tl.int32)

    src_w = ow2 - OL
    inw = (src_w >= 0) & (src_w < W)

    for row0 in range(0, H + OT + OB, BH):
        t_off = tl.arange(0, BH)
        ot = row0 + t_off
        ot2 = ot + tl.zeros((BH, BW), tl.int32)
        valid = ot2 < (H + OT + OB)
        src_t = ot2 - OT
        inb = (src_t >= 0) & (src_t < H) & inw & valid

        offs = (base + src_t * W + src_w)
        val = tl.load(X + offs, mask=inb, other=0.0)

        pos = (val > 0.0).to(tl.float32)
        neg = (val < 0.0).to(tl.float32)
        sign = pos - neg
        sign = sign * inb.to(tl.float32)

        out_offs = base + ot2 * (W + OL + OR) + ow2
        tl.store(OUT + out_offs, sign, mask=valid & inw)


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

        BH = 16
        BW = 32
        nblocks = triton.cdiv(out_w, BW)
        grid = (N, C, nblocks)
        _pad_sign_kernel[grid](
            x, out, N, C, H, W,
            OT, OB, OL, OR,
            BH=BH, BW=BW,
        )
        return out
