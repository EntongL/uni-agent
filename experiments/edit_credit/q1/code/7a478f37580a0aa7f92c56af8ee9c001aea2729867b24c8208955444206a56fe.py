import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(
    X, O,
    nC, in_H, in_W,
    out_H, out_W,
    KH, KW,
    dH, dW,
    pH, pW,
    sH, sW,
    BLK: tl.constexpr,
):
    nCkhw = nC * KH * KW
    n_out = out_H * out_W
    lin = tl.program_id(0)
    b = lin // (nCkhw * n_out)
    r = lin % (nCkhw * n_out)
    q = r // n_out
    out_j = r % n_out
    out_i = out_j // out_W
    out_w = out_j % out_W

    ch = q // (KH * KW)
    rem = q % (KH * KW)
    kk = rem // KW
    ww = rem % KW

    in_h = out_i * sH - pH + kk * dH
    in_w = out_w * sW - pW + ww * dW
    valid = (in_h >= 0) & (in_h < in_H) & (in_w >= 0) & (in_w < in_W)

    offs = tl.arange(0, BLK)
    src_off = ((b * nC + offs) * in_H + in_h) * in_W + in_w
    val = tl.load(X + src_off, mask=valid, other=0.0)
    val = tl.maximum(val, 0.0)

    base = ((b * nCkhw + q) * n_out + out_j).to(tl.int64)
    dst = base + offs * 0
    tl.store(O + dst, val)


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

        out = torch.empty((nB, nC * KH * KW, out_H * out_W),
                          device=x.device, dtype=x.dtype)

        n_lin = nB * (nC * KH * KW) * out_H * out_W
        _relu_unfold_kernel[(n_lin,)](
            x, out, nC, in_H, in_W, out_H, out_W,
            KH, KW, dH, dW, pH, pW, sH, sW, BLK=nC,
        )
        return out
