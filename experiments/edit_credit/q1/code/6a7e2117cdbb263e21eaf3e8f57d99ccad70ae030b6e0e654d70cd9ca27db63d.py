import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    Xp, Wp, Op,
    N, H, W, NCH, OCH, OCW,
    PH, PW,
    VALUE,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # row-major flattened output index -> (b, c, oh, ow)
    ow = offs % OCW
    tmp = offs // OCW
    oh = tmp % OCH
    tmp = tmp // OCH
    c = tmp % NCH
    b = tmp // NCH

    ih = oh - PH
    iw = ow - PW
    in_b = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    xoff = ((b * NCH + c) * H + ih) * W + iw
    xval = tl.load(Xp + xoff, mask=mask & in_b, other=VALUE)
    xp = tl.where(in_b, xval, VALUE)

    woff = ((b * NCH + c) * OCH + oh) * OCW + ow
    w = tl.load(Wp + woff, mask=mask, other=0.0)

    # torch.addcmul(x, weight, x) = x + weight * x
    out = xp + w * xp
    tl.store(Op + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        b, c, h, w = x.shape
        ph = self.pad_height
        pw = self.pad_width
        och = h + 2 * ph
        ocw = w + 2 * pw
        n = b * c * och * ocw
        out = torch.empty((b, c, och, ocw), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _pad_addcmul_kernel[grid](
            x, self.weight, out,
            n, h, w, c, och, ocw,
            ph, pw,
            self.value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
