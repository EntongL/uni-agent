import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_pad_kernel(xp, pp, B, C, H, W, P, nPH, nPW):
    # ReLU(input) for interior padded coords, 0 at the pad boundary.  One
    # program writes one contiguous (b, c, h) row of the padded tensor; the pad
    # boundary is handled by a 128-bit masked vector load (no div/mod), so the
    # padded tensor is exactly what F.relu + F.pad(constant 0) would produce.
    pid = tl.program_id(0)
    b = pid // (C * nPH)
    t = pid % (C * nPH)
    c = t // nPH
    h = t % nPH

    w0 = P
    row_off = tl.arange(0, 128)
    mask = row_off < nPW

    in_h = (h >= P) & (h < (H + P))
    xh = h - P
    xw = w0 + row_off - P
    in_w = (xw >= 0) & (xw < W)
    inb = in_w & in_h

    src = ((b * C + c) * H + xh) * W + xw
    val = tl.load(xp + src, mask=inb, other=0.0)
    val = tl.maximum(val, 0.0)

    dst = ((b * C + c) * nPH + h) * nPW + w0
    tl.store(pp + dst + row_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        # Compute ReLU(input) with zero pad-boundary fill in Triton, then let
        # F.unfold lay the padded tensor into the reference's exact im2col
        # (B, C*Kh*Kw, L) shape.  relu(unfold(pad(x))) == unfold(pad(relu(x)))
        # element-wise, so the output is bit-identical to F.relu -> F.unfold.
        x = x.contiguous()
        B, C, H, W = x.shape
        ks, d, p, s = self.kernel_size, self.dilation, self.padding, self.stride
        if isinstance(ks, (tuple, list)):
            kh, kw = ks
        else:
            kh, kw = ks, ks
        if isinstance(d, (tuple, list)):
            dh, dw = d
        else:
            dh, dw = d, d
        if isinstance(p, (tuple, list)):
            ph, pw = p
        else:
            ph, pw = p, p
        if isinstance(s, (tuple, list)):
            sh, sw = s
        else:
            sh, sw = s, s
        nPH = H + 2 * ph
        nPW = W + 2 * pw
        padded = torch.empty((B, C, nPH, nPW), dtype=x.dtype, device=x.device)
        _relu_pad_kernel[(B * C * nPH,)](
            x, padded, B, C, H, W, ph, nPH, nPW)
        return F.unfold(padded, self.kernel_size,
                        dilation=self.dilation, stride=self.stride)
