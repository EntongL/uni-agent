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
    out_HW,
    BLK: tl.constexpr,
):
    # one program per row of the unfold (b, q, out_j); offs = channel c.
    nCkhw = nC * KH * KW
    lin = tl.program_id(0)
    b = lin // (nCkhw * out_HW)
    r = lin % (nCkhw * out_HW)
    q = r // out_HW
    out_j = r % out_HW
    out_i = out_j // out_W
    out_w = out_j % out_W

    k = q // (KW * nC)
    w = (q // nC) % KW
    c = q % nC

    in_h = out_i * sH - pH + k * dH
    in_w = out_w * sW - pW + w * dW
    ok = (in_h >= 0) & (in_h < in_H) & (in_w >= 0) & (in_w < in_W)

    offs = tl.arange(0, BLK)
    cmask = offs < nC
    csafe = tl.where(cmask, offs, 0)
    src = ((b * nC + csafe) * in_H + in_h) * in_W + in_w
    val = tl.load(X + src, mask=cmask, other=0.0)
    val = tl.maximum(val, 0.0)
    if ok:
        row = ((b * nCkhw + q) * out_HW + out_j).to(tl.int64)
        tl.store(O + row + offs, val, mask=cmask)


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
        BLK = triton.next_power_of_2(nC)
        n_lin = nB * nCkhw * out_HW
        _relu_unfold_kernel[(n_lin,)](
            x, out, nC, in_H, in_W, out_H, out_W,
            KH, KW, dH, dW, pH, pW, sH, sW, out_HW, BLK=BLK,
        )
        return out
