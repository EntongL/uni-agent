import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nearest_interp_min_kernel(
    X, Y,
    B, C, H, W, OH, OW,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * OH * OW
    mask = offs < total

    # decompose linear index into (b, c, oh, ow)
    ow = offs % OW
    tmp = offs // OW
    oh = tmp % OH
    tmp = tmp // OH
    c = tmp % C
    b = tmp // C

    # nearest-neighbor source indices: floor((o + 0.5) * S_in / S_out)
    ih = ((oh + 0.5) * H / OH).to(tl.int32)
    iw = ((ow + 0.5) * W / OW).to(tl.int32)

    xptr = X + ((b * C + c) * H + ih) * W + iw
    val = tl.load(xptr, mask=mask)
    val = tl.minimum(val, 0.5)
    yptr = Y + offs
    tl.store(yptr, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        B, C, H, W = x.shape
        OH, OW = self.size
        y = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)
        total = B * C * OH * OW
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _nearest_interp_min_kernel[grid](
            x, y, B, C, H, W, OH, OW, BLOCK_SIZE=BLOCK_SIZE
        )
        return y
