import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(X, Y,
                     B, C, H, W, OH, OW,
                     BL, BR, BT, BB,
                     TILE: tl.constexpr):
    # Each program handles one (b, c, h) and a TILE-wide chunk of the padded width.
    # Output width OW is padded, source width W is the inner region.
    # Since sign is applied, padding columns are always 0.
    pid = tl.program_id(0)
    OWt = OW // TILE
    b = pid // (C * H * OWt)
    rem = pid % (C * H * OWt)
    c = rem // (H * OWt)
    rem2 = rem % (H * OWt)
    h = rem2 // OWt
    wblk = rem2 % OWt

    o = wblk * TILE + tl.arange(0, TILE)
    sw = o - BL
    valid = (sw >= 0) & (sw < W)
    xv = tl.load(X + ((b * C + c) * H + h) * W + sw, mask=valid, other=0.0)
    s = tl.where(xv > 0, 1.0, tl.where(xv < 0, -1.0, 0.0))
    tl.store(Y + ((b * C + c) * OH + h) * OW + o, s)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        B, C, H, W = x.shape
        pad = self.value
        BL, BR, BT, BB = pad[0], pad[1], pad[2], pad[3]
        OW = W + BL + BR
        OH = H + BT + BB
        y = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)

        TILE = 16
        while OW % TILE != 0:
            TILE *= 2
        OWt = OW // TILE
        grid = (B * C * H * OWt,)

        _pad_sign_kernel[(grid,)](x, y, B, C, H, W, OH, OW,
                                  BL, BR, BT, BB, TILE=TILE)
        return y
