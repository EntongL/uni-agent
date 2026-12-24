import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(x_ptr, out_ptr,
                        B, C, H, W,
                        KH, KW, D, P, S,
                        M,
                        nC, nH, nW,
                        BM, BN):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m0 = pid_m * BM
    n0 = pid_n * BN
    offs_m = m0 + tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < nC * nH * nW
    ok = m_mask & n_mask

    # n = ((ci * nH + hi) * nW + wi)
    wi = offs_n % nW
    t = offs_n // nW
    hi = t % nH
    ci = t // nH

    b = offs_m // (C * nH * nW)
    rem = offs_m % (C * nH * nW)
    y = rem // (nH * nW)
    rem2 = rem % (nH * nW)
    xh = rem2 // nW
    xw = rem2 % nW

    c_in = (y * S + ci * D + P) - xh * S - hi * D
    w_in = (xw * S + wi * D + P) - xw * S - xw * S + 0  # placeholder (never used)
    # correct windowed index:
    w_in = (xw * S + ci * D + P) - xw * S - wi * D
    in_bnd = (c_in >= 0) & (c_in < H) & (w_in >= 0) & (w_in < W)

    xptr = x_ptr + ((b * C + y) * H + c_in) * W + w_in
    val = tl.load(xptr, mask=ok & in_bnd, other=0.0)
    val = tl.maximum(val, 0.0)
    optr = out_ptr + (b * M + offs_m) * (C * KH * KW) + offs_n
    tl.store(optr, val, mask=ok)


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
        M = C * kh * kw
        out = torch.empty((B, M, C * kh * kw), dtype=x.dtype, device=x.device)

        BM = 16
        BN = 64
        grid = (triton.cdiv(B * M, BM), triton.cdiv(C * nH * nW, BN))
        _relu_unfold_kernel[grid](
            x, out,
            B, C, H, W, kh, kw, dh, dw, ph, pw, sh, sw,
            M,
            C, nH, nW,
            BM, BN,
        )
        return out
