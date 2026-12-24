import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(
    X, O,
    nB, nC, in_H, in_W, out_HW,
    KH, KW, dH, dW, pH, pW, sH, sW,
    out_W,
    nO,
    BLK: tl.constexpr,
):
    # Each program handles a contiguous run of nC C-values in a single
    # (b, q, out_j) cell of the unfolded output.  For a fixed (b, q, out_j) the
    # nC output values are consecutive in O, so they are stored contiguously.
    c0 = tl.program_id(0)
    c1 = tl.program_id(1)
    offs = tl.arange(0, BLK)
    cvec = c0 * BLK + offs                      # C-value (lane) within the tile
    cmask = cvec < nC
    for base in tl.range(c1, nO, 256):
        # base = b*(out_HW*C*Kh*Kw) + q*out_HW + out_j   (q = c*Kh*Kw + kh*Kw + kw)
        out_j = base % out_HW
        qj = base // out_HW
        q = qj // out_HW
        b = qj // (out_HW * (nC * KH * KW))
        out_i = out_j // out_W
        out_w = out_j % out_W
        c = q // (KH * KW)
        rkh = q % (KH * KW)
        kh = rkh // KW
        kw = rkh % KW
        in_h = out_i * sH - pH + kh * dH
        in_w = out_w * sW - pW + kw * dW
        valid = (in_h >= 0) & (in_h < in_H) & (in_w >= 0) & (in_w < in_W) & cmask
        cc = tl.where(cmask, cvec, 0)
        src = ((b * nC + cc) * in_H + in_h) * in_W + in_w
        x = tl.load(X + src, mask=valid, other=0.0)   # padding -> other=0.0
        x = tl.maximum(x, 0.0)
        obase = ((b * (nC * KH * KW) + q) * out_HW + out_j) * nC
        tl.store(O + (obase + cc).to(tl.int64), x, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        nB, nC, in_H, in_W = x.shape
        if isinstance(self.kernel_size, int):
            KH = KW = self.kernel_size
        else:
            KH, KW = self.kernel_size
        if isinstance(self.dilation, int):
            dH = dW = self.dilation
        else:
            dH, dW = self.dilation
        if isinstance(self.padding, int):
            pH = pW = self.padding
        else:
            pH, pW = self.padding
        if isinstance(self.stride, int):
            sH = sW = self.stride
        else:
            sH, sW = self.stride

        out_H = (in_H + 2 * pH - dH * (KH - 1) - 1) // sH + 1
        out_W = (in_W + 2 * pW - dW * (KW - 1) - 1) // sW + 1
        out_HW = out_H * out_W
        nCkhw = nC * KH * KW
        out = torch.empty((nB, nCkhw, out_HW), device=x.device, dtype=x.dtype)
        BLK = 32
        nCdiv = (nC + BLK - 1) // BLK
        _relu_unfold_kernel[(nCdiv, 32)](
            x, out, nB, nC, in_H, in_W, out_HW,
            KH, KW, dH, dW, pH, pW, sH, sW, out_W, nB * nCkhw * out_HW, BLK=BLK,
        )
        return out
