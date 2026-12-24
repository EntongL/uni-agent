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

    ow = wblk * BW + tl.arange(0, BW)          # (BW,) output col
    omask = ow < OW
    jv = tl.arange(0, KWW)                      # (KWW,)

    plane = nc.to(tl.int64) * (H * W)
    col_off = (ow * SW)[:, None] + jv[None, :]  # (BW, KWW)

    neg_inf = float("-inf")
    mx = tl.full((BW,), neg_inf, tl.float32)
    for i in tl.static_range(KHH):
        row_off = (oh * SH + i) * W
        ptr = X + plane + (row_off + col_off)   # (BW, KWW)
        vals = tl.load(ptr, mask=omask[:, None], other=neg_inf)
        mx = tl.maximum(mx, tl.max(vals, axis=1))

    y = tl.where(mx > 0, mx, mx * 0.01)
    y = tl.where(y < 0, tl.exp(y) - 1, y)

    yptr = Y + plane + oh * SH * 0 + ow
    tl.store(yptr, y, mask=omask)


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
