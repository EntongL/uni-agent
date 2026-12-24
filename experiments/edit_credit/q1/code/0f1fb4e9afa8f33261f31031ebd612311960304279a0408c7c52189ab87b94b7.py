import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(xp, op,
                        B, C, H, W,
                        KH, KW, D, P, S,
                        M, N, nH, nW,
                        BM, BN):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    # m = (c*nH + hi)*nW + w ; n = (ci*nH + hi)*nW + wi
    w = offs_m % nW
    t = offs_m // nW
    hi = t % nH
    c = t // nH

    wi = offs_n % nW
    u = offs_n // nW
    hi2 = u % nH
    ci = u // nH

    b = offs_m // M

    xh = c * S + ci * D - hi * D
    xw = w * S + wi * D - hi * D
    inb = (xh >= 0) & (xh < H) & (xw >= 0) & (xw < W)

    xp2 = xp + (((b * C + c) * H + xh) * W + xw)
    val = tl.load(xp2, mask=inb, other=0.0)
    val = tl.maximum(val, 0.0)

    optr = op + (b * M + offs_m) * N + offs_n
    tl.store(optr, val, mask=(offs_m < B * M) & (offs_n < N))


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
        nH = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        nW = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        M = C * nH * nW
        N = kh * kw
        out = torch.empty((B, M, N), dtype=x.dtype, device=x.device)

        BM = 16
        BN = 64
        grid = (triton.cdiv(B * M, BM), triton.cdiv(N, BN))
        _relu_unfold_kernel[grid](
            x, out,
            B, C, H, W,
            kh, kw, dh, dw, ph, pw, sh, sw,
            M, N, nH, nW,
            BM, BN,
        )
        return out
