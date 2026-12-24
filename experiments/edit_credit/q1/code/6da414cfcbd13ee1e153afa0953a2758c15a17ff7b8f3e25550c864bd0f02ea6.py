import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_pad_kernel(xp, op,
                            B, C, H, W, P,
                            nPH, nPW,
                            BM, BN):
    # Tile over the padded spatial grid.  Each (h, w) block element of the
    # padded tensor is ReLU(input) when the coordinate falls inside the real
    # tensor, else 0 (constant pad).  The padded tensor is written contiguously
    # as (B, C, nPH, nPW); the subsequent F.unfold reads it back in the exact
    # im2col layout the reference produces.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    om = pid_m * BM + tl.arange(0, BM)
    on = pid_n * BN + tl.arange(0, BN)

    # m = (b*C + c)*nPH + h   ;  n = w
    w = on
    t = om
    h = t % nPH
    u = t // nPH
    c = u % C
    b = u // C

    in_h = (h >= P) & (h < (H + P))
    in_w = (w >= P) & (w < (W + P))
    xh = h - P
    xw = w - P
    inb = in_h & in_w

    xp2 = xp + (((b * C + c) * H + xh) * W + xw)
    val = tl.load(xp2, mask=inb, other=0.0)
    val = tl.maximum(val, 0.0)

    optr = op + (((b * C + c) * nPH + h) * nPW + w)
    tl.store(optr, val, mask=(om < B * C * nPH) & (on < nPW))


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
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

        BM = 128
        BN = 64
        grid = (triton.cdiv(B * C * nPH, BM), triton.cdiv(nPW, BN))
        _relu_unfold_pad_kernel[grid](
            x, padded,
            B, C, H, W, ph,
            nPH, nPW,
            BM, BN,
        )
        return F.unfold(padded, self.kernel_size,
                        dilation=self.dilation, stride=self.stride)
