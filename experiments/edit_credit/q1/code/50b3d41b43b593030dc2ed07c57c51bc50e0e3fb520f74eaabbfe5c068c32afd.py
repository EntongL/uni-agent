import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyelu_elu_kernel(
    X, Y,
    C, H, W, OW,
    SH, SW,
    KHH: tl.constexpr, KWW: tl.constexpr,
    BW: tl.constexpr,
):
    nc = tl.program_id(0)
    oh = tl.program_id(1)
    wblk = tl.program_id(2)

    ow = wblk * BW + tl.arange(0, BW)          # output col
    omask = ow < OW
    jv = tl.arange(0, KWW)                      # pool horizontal offset
    iv = tl.arange(0, KHH)                      # pool vertical offset

    xrow = X + nc.to(tl.int64) * (H * W)
    yrow = Y + nc.to(tl.int64) * (H * W)

    # source row offsets: (oh + i) * SH  for i in [0,KHH)
    ih = (oh * SH) + iv * SH                    # (KHH,) source row base
    iw = (ow * SW)[:, None] + jv[None, :]       # (BW, KWW) source col base

    neg_inf = float("-inf")
    mx = tl.full((KHH, BW), neg_inf, tl.float32)
    for i in tl.static_range(KHH):
        rbase = xrow + (oh * SH + i * SH) * W
        # (BW, KWW)
        vals = tl.load(rbase[:, None] + iw, mask=omask[:, None], other=neg_inf)
        mx = tl.maximum(mx, tl.max(vals, axis=1)[None, :])

    y = tl.max(mx, axis=0)
    y = tl.where(y > 0, y, y * 0.01)
    y = tl.where(y < 0, tl.exp(y) - 1, y)

    tl.store(yrow + ow, y, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh = int(kernel_size[0])
            self.kw = int(kernel_size[1])
        else:
            self.kh = int(kernel_size)
            self.kw = int(kernel_size)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        sh, sw = kh, kw
        OH = (H - kh) // sh + 1
        OW = (W - kw) // sw + 1
        y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        BW = 64
        grid = (N * C, OH, triton.cdiv(OW, BW))
        _maxpool_leakyelu_elu_kernel[grid](
            x, y, C, H, W, OW, sh, sw,
            KHH=kh, KWW=kw, BW=BW,
        )
        return y
