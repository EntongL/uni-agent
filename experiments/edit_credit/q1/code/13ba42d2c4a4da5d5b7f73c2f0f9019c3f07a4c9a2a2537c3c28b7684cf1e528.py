import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(
    X, O,
    nB, nC, in_H, in_W, out_H, out_W,
    KH, KW, dH, dW, pH, pW, sH, sW,
    nCkhw, nO,
    BLK: tl.constexpr,
):
    # x is F.relu'd elementwise, then unfolded.  The unfolded tensor is a flat
    # (B, L, C*Kh*Kw) tensor whose innermost dim is the (c, kh, kw) product,
    # with c fastest (a cell's nC values are consecutive, nCkhw apart).
    # One output element (flat index e = (b*out_HW + out_j)*nCkhw + c*nCkhw
    # + (kh*KW + kw)*nC) reads relu(x[b, c, in_h, in_w]) where
    #   in_h = (out_j//out_W)*sH - pH + kh*dH
    #   in_w = (out_j% out_W)*sW - pW + kw*dW
    # and is 0.0 when (in_h, in_w) is out of the input window (padding).
    offs = tl.arange(0, BLK)
    for e in tl.range(tl.program_id(1), nO, 256):
        out_j = e % out_HW
        e0 = e // out_HW
        q = e0 % nCkhw
        b = e0 // nCkhw
        c = q // (KH * KW)
        rkh = q % (KH * KW)
        kh = rkh // KW
        kw = rkh % KW
        out_i = out_j // out_W
        out_w = out_j % out_W
        in_h = out_i * sH - pH + kh * dH
        in_w = out_w * sW - pW + kw * dW
        valid = (in_h >= 0) & (in_h < in_H) & (in_w >= 0) & (in_w < in_W)
        cvec = c * BLK + offs
        cmask = cvec < nC
        cc = tl.where(cmask, cvec, 0)
        xm = tl.load(X + ((b * nC + cc) * in_H + in_h) * in_W + in_w,
                     mask=cmask & valid, other=0.0)
        val = tl.where(valid, tl.maximum(xm, 0.0), 0.0)
        tl.store(O + (e0 * nCkhw + cc * nCkhw + rkh).to(tl.int64), val, mask=cmask)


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
        nO = nB * out_HW * nCkhw
        out = torch.empty(nO, device=x.device, dtype=x.dtype)
        BLK = 32
        _relu_unfold_kernel[(1, 16)](
            x, out, nB, nC, in_H, in_W, out_H, out_W,
            KH, KW, dH, dW, pH, pW, sH, sW, nCkhw, nO, BLK=BLK,
        )
        return out
