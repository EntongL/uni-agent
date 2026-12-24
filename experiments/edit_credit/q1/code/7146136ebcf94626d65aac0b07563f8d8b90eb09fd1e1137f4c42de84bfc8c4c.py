import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sigmoid_general(
    Xp, Op,
    N, C, H, W,
    Ho, Wo,
    pl, pr, pt, pb,
    total_out,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    mask = offs < total_out

    offs_w = offs % Wo
    tmp = offs // Wo
    offs_h = tmp % Ho
    tmp = tmp // Ho
    offs_c = tmp % C
    offs_n = tmp // C

    # interior when input coords valid: hi=h-pt in [0,H), wi=w-pl in [0,W)
    hi = offs_h - pt
    wi = offs_w - pl
    interior = (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)

    in_hw = H * W
    in_c = C * in_hw
    in_idx = offs_n * in_c + offs_c * in_hw + hi * W + wi

    xmask = mask & interior
    xv = tl.load(Xp + in_idx, mask=xmask, other=0.0)
    sig = tl.sigmoid(xv)
    val = tl.where(interior, sig, 0.5)
    val = tl.where(mask, val, 0.0)
    tl.store(Op + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, pad_size):
        super().__init__()
        self.pad = pad_size
        # pad_size = (left, right, top, bottom) applied to last two dims (W, H)
        self.pl = pad_size[0]
        self.pr = pad_size[1]
        self.pt = pad_size[2]
        self.pb = pad_size[3]

    def forward(self, x):
        N, C, H, W = x.shape
        Ho = H + self.pt + self.pb
        Wo = W + self.pl + self.pr
        total_out = N * C * Ho * Wo
        out = torch.empty((N, C, Ho, Wo), dtype=x.dtype, device=x.device)

        _pad_sigmoid_general[(triton.cdiv(total_out, 128),)](
            x, out, N, C, H, W, Ho, Wo,
            self.pl, self.pr, self.pt, self.pb,
            total_out, BLK=128,
        )
        return out
