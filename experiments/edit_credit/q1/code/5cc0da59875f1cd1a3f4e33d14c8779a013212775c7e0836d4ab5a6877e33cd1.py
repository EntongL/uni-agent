import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad2d_gt_kernel(Xp, Op,
                         B, C, H, W, OH, OW,
                         top, left,
                         threshold,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * OH * OW
    mask = offs < total

    # decompose flat output index into (b, c, oh, ow)
    ow = offs % OW
    t1 = offs // OW
    oh = t1 % OH
    t2 = t1 // OH
    c = t2 % C
    b = t2 // C

    vin_h = (oh >= top) & (oh < top + H)
    vin_w = (ow >= left) & (ow < left + W)
    valid = vin_h & vin_w

    sh = oh - top
    sw = ow - left
    shc = tl.where(vin_h, sh, 0)
    swc = tl.where(vin_w, sw, 0)

    srcc = ((b * C + c) * H + shc) * W + swc

    xval = tl.load(Xp + srcc, mask=mask & valid, other=0.0)
    res = (xval > threshold) & valid
    tl.store(Op + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, threshold):
        super().__init__()
        # ZeroPad2d padding_size order: (left, right, top, bottom)
        left, right, top, bottom = padding_size
        self.left = int(left)
        self.right = int(right)
        self.top = int(top)
        self.bottom = int(bottom)
        self.threshold = float(threshold)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        top = self.top
        bottom = self.bottom
        left = self.left
        right = self.right
        OH = H + top + bottom
        OW = W + left + right

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=torch.bool)

        total = B * C * OH * OW
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _zeropad2d_gt_kernel[grid](
            x, out,
            B, C, H, W, OH, OW,
            top, left,
            self.threshold,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
