import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyelu_elu_kernel(
    X, Y,
    C, H, W, OW,
    KHH: tl.constexpr, KWW: tl.constexpr,
    BW: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    oh = tl.program_id(2)
    wblk = tl.program_id(3)

    ow = wblk * BW + tl.arange(0, BW)          # output col
    omask = ow < OW
    jv = tl.arange(0, KWW)                      # pool horizontal offset

    xrow = X + (n * C + c).to(tl.int64) * (H * W)
    yrow = Y + (n * C + c).to(tl.int64) * (H * W)

    neg_inf = float("-inf")
    mx = tl.full((KHH, BW), neg_inf, tl.float32)
    for i in tl.static_range(KHH):
        base = xrow + (oh + i) * W
        src = ow[:, None] + jv[None, :]         # (BW, KWW) source cols
        smask = (src < W) & omask[:, None]
        vals = tl.load(base[:, None] + src, mask=smask, other=neg_inf)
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
        OH = H - kh + 1
        OW = W - kw + 1
        y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        BW = 64
        grid = (N, C, OH, triton.cdiv(OW, BW))
        _maxpool_leakyelu_elu_kernel[grid](
            x, y, C, H, W, OW,
            KHH=kh, KWW=kw, BW=BW,
        )
        return y
