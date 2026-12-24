import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_kernel(X, Y, B, C, H, W, OH, OW, OW2, scale, NUM, BLOCK_SIZE: tl.constexpr):
    # OW2 = OW (output width); used for flat decomposition
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < NUM

    # Y flat index = ((b * C + c) * OH + oH) * OW + oW
    # decompose flat y-index into (b, c, oH, oW)
    oW = offs % OW2
    t1 = offs // OW2
    oH = t1 % OH
    t2 = t1 // OH
    c = t2 % C
    b = t2 // C

    ih = oH // scale
    iw = oW // scale

    # input contiguous index: ((b * C + c) * H + ih) * W + iw
    x_off = ((b * C + c) * H + ih) * W + iw
    val = tl.load(X + x_off, mask=mask)
    tl.store(Y + offs, -val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        s = self.scale_factor
        OH = H * s
        OW = W * s
        NUM = B * C * OH * OW
        y = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 32
        # keep total programs <= 65535
        grid = (triton.cdiv(NUM, BLOCK_SIZE),)
        _upsample_neg_kernel[grid](x, y, B, C, H, W, OH, OW, OW, s, NUM, BLOCK_SIZE=BLOCK_SIZE)
        return y
