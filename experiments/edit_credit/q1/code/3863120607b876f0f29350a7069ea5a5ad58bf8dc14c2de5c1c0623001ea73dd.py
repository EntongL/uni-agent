import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_gt_kernel(
    X, OUT,
    nC, nH, nW,          # input channel/spatial dims
    oH, oW,              # output H, W (after pad)
    top_pad, left_pad,   # H_top, W_left
    threshold,
    TILE_OH: tl.constexpr,
    TILE_OW: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    oh0 = pid_h * TILE_OH
    ow0 = pid_w * TILE_OW

    oh = oh0 + tl.arange(0, TILE_OH)
    ow = ow0 + tl.arange(0, TILE_OW)

    # source indices (input is unpadded at offset top_pad/left_pad)
    sh = oh - top_pad
    sw = ow - left_pad

    base = X + (pid_n * nC + pid_c) * (nH * nW)

    inb = (sh[:, None] >= 0) & (sh[:, None] < nH) & (sw[None, :] >= 0) & (sw[None, :] < nW)
    ohv = (oh < oH)
    owv = (ow < oW)
    valid = inb & ohv[:, None] & owv[None, :]

    off = tl.where(inb, sh[:, None] * nW + sw[None, :], tl.zeros((TILE_OH, TILE_OW), tl.int32))
    val = tl.load(base + off, mask=valid, other=0.0)

    res = (val > threshold) & valid

    obase = OUT + (pid_n * nC + pid_c) * (oH * oW)
    oaddr = obase + oh[:, None] * oW + ow[None, :]
    tl.store(oaddr, res, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, padding_size, threshold):
        super().__init__()
        # padding_size = (pad_left, pad_right, pad_top, pad_bottom)
        pl, pr, pt, pb = padding_size
        self.pl = int(pl)
        self.pr = int(pr)
        self.pt = int(pt)
        self.pb = int(pb)
        self.threshold = float(threshold)

    def forward(self, x):
        N, C, H, W = x.shape
        oH = H + self.pt + self.pb
        oW = W + self.pl + self.pr

        dev = x.device
        out_b = torch.empty((N, C, oH, oW), device=dev, dtype=torch.bool)

        x2 = x.contiguous()

        TILE_OH = 8
        TILE_OW = 16
        grid = (
            N, C,
            triton.cdiv(oH, TILE_OH),
            triton.cdiv(oW, TILE_OW),
        )
        _zeropad_gt_kernel[grid](
            x2, out_b,
            C, H, W,
            oH, oW,
            self.pt, self.pl,
            self.threshold,
            TILE_OH=TILE_OH, TILE_OW=TILE_OW,
        )

        return out_b


def get_inputs():
    batch_size = 16
    height = 32
    width = 32
    channels = 3
    x = torch.randn(batch_size, channels, height, width)
    return [x]


def get_init_inputs():
    return [(1, 2, 1, 2), 0.5]
