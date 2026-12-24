import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_leakyrelu_elu_kernel(
    X, Y,
    C, H, W, OH, OW,
    SH, SW,
    KH: tl.constexpr, KW: tl.constexpr,
    BW: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    oh = tl.program_id(2)
    wblk = tl.program_id(3)

    ow = wblk * BW + tl.arange(0, BW)              # (BW,) output columns
    omask = ow < OW
    jv = tl.arange(0, KW)                          # (KW,) horizontal window

    # Input base: x[n, c, :, :] ; Output base: y[n, c, oh, :]
    in_plane = (n * C + c).to(tl.int64) * (H * W)
    out_plane = ((n * C + c) * OH + oh).to(tl.int64) * OW

    col_off = (ow * SW)[:, None] + jv[None, :]     # (BW, KW)
    neg_inf = float("-inf")
    mx = tl.full((BW,), neg_inf, tl.float32)
    for i in tl.static_range(KH):
        row_off = (oh * SH + i) * W
        ptr = X + in_plane + (row_off + col_off)   # (BW, KW)
        vals = tl.load(ptr, mask=omask[:, None], other=neg_inf)
        mx = tl.maximum(mx, tl.max(vals, axis=1))

    # LeakyReLU (default negative_slope=0.01)
    y = tl.where(mx > 0, mx, mx * 0.01)
    # ELU (default alpha=1.0): exp(x) - 1 for x < 0, else x
    y = tl.where(y < 0, tl.exp(y) - 1, y)

    yptr = Y + out_plane + ow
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
        sh, sw = kh, kw  # nn.MaxPool2d default: stride == kernel_size
        OH = (H - kh) // sh + 1
        OW = (W - kw) // sw + 1
        y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        BW = 32
        grid = (N, C, OH, triton.cdiv(OW, BW))
        _maxpool2d_leakyrelu_elu_kernel[grid](
            x, y, C, H, W, OH, OW, sh, sw,
            KH=kh, KW=kw, BW=BW,
        )
        return y
