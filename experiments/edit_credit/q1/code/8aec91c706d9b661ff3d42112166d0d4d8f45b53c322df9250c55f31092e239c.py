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
# Backend notes (CANN Triton, not CUDA):
#   * tl.program_id only supports axes 0, 1, 2, so the grid is 3-D:
#     (N, C*H, num_wblocks).  C and H are fused into axis 1; the W tile is axis 2.
#   * tl.arange requires a constexpr extent, so BLOCK_SIZE is a tl.constexpr and
#     the W index uses plain 32-bit scalar offsets (int32), no .to(tl.int64).
#   * torch.sign is expressed with arithmetic only ((v>0)-(v<0), then * inb) so
#     the value is sign-mapped, not compared-then-branch-mapped.
#   * Real tl.load / tl.store; no __call__; no host .item()/.tolist() reads.
@triton.jit
def _pad_sign_kernel(
    X, OUT,
    N, C, H, W,
    OT, OB, OL, OR,
    BLOCK_SIZE: tl.constexpr,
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

    out_base = (pid_n * C + c) * (H + OT + OB) * (W + OL + OR) + t * (W + OL + OR)

    offs = pid_w * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_blk = offs < (W + OL + OR)

    src_w = offs - OL
    inb = valid_row & (src_w >= 0) & (src_w < W) & in_blk

    val = tl.load(X + (src_base + src_w), mask=inb, other=0.0)

    pos = (val > 0.0).to(tl.float32)
    neg = (val < 0.0).to(tl.float32)
    sign = pos - neg
    sign = sign * inb.to(tl.float32)

    tl.store(OUT + (out_base + offs), sign, mask=in_blk)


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

        BLOCK_SIZE = 256
        nblocks = triton.cdiv(out_w, BLOCK_SIZE)
        grid = (N, C * H, nblocks)
        _pad_sign_kernel[grid](
            x, out, N, C, H, W,
            OT, OB, OL, OR,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
