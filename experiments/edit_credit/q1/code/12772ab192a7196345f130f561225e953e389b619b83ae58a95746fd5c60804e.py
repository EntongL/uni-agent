import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyelu_elu_kernel(
    X, Out,
    H, W, C, OH, OW,
    KH: tl.constexpr, KW: tl.constexpr,
    BH: tl.constexpr, BW: tl.constexpr,
    STRIDE_H: tl.constexpr, STRIDE_W: tl.constexpr,
    NEG_SLOPE, ALPHA, ONE,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_bc = tl.program_id(2)
    b = pid_bc // C
    c = pid_bc % C

    oh = pid_h * BH
    ow = pid_w * BW

    ioh = tl.arange(0, BH)
    iow = tl.arange(0, BW)

    base = (b * C + c) * H * W
    # input coords of the top-left of each output window
    ih0 = oh + ioh * STRIDE_H
    iw0 = ow + iow * STRIDE_W

    # window mask (constant per program)
    m_in = ioh < OH
    n_in = iow < OW
    win = (m_in[:, None] & n_in[None, :]).to(X.dtype.element_ty)

    neg_inf = float("-inf")
    mx = tl.full([BH, BW], neg_inf, dtype=X.dtype.element_ty)

    for i in tl.static_range(KH):
        for j in tl.static_range(KW):
            ih = ih0 + i
            iw = iw0 + j
            ptr = X + base + ih[:, None] * W + iw[None, :]
            valid = m_in[:, None] & n_in[None, :] & (ih[:, None] < H) & (iw[None, :] < W)
            val = tl.load(ptr, mask=valid, other=neg_inf)
            mx = tl.maximum(mx, val)

    lr = tl.where(mx < 0, mx * NEG_SLOPE, mx)
    pos = lr > 0
    neg_part = ONE - tl.exp(-lr)
    lr2 = tl.where(pos, lr, ALPHA * neg_part)

    # output coords
    out_h = oh + ioh
    out_w = ow + iow
    optr = Out + (b * C + c) * OH * OW + out_h[:, None] * OW + out_w[None, :]
    tl.store(optr, lr2, mask=m_in[:, None] & n_in[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        if isinstance(kernel_size, (tuple, list)):
            self.kh = int(kernel_size[0])
            self.kw = int(kernel_size[1])
        else:
            self.kh = int(kernel_size)
            self.kw = int(kernel_size)
        self.maxpool2d = nn.MaxPool2d(kernel_size)
        self.leakyrelu = nn.LeakyReLU()

    def forward(self, x):
        bsz, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        sh, sw = kh, kw  # MaxPool2d default stride == kernel_size
        OH = (H - kh) // sh + 1
        OW = (W - kw) // sw + 1

        out = torch.empty((bsz, C, OH, OW), device=x.device, dtype=x.dtype)

        # choose a block that keeps BH*BW reasonable while covering OH/OW
        BH = 1
        BW = 64
        grid = (triton.cdiv(OH, BH), triton.cdiv(OW, BW), bsz * C)
        _maxpool_leakyelu_elu_kernel[grid](
            x, out,
            H, W, C, OH, OW,
            KH=kh, KW=kw,
            BH=BH, BW=BW,
            STRIDE_H=sh, STRIDE_W=sw,
            0.01, 1.0, 1.0,
        )
        return out
