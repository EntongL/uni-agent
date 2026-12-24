import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(X, OUT,
                        C, H, W,
                        Hout, Wout,
                        kh, kw, L,
                        dh, dw, pt, pl, sh, sw,
                        BM: tl.constexpr):
    # one output column m per lane; program dims: (m-block, channel c, batch n)
    pid_m = tl.program_id(0)
    c = tl.program_id(1)
    n = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    m_ok = offs_m < L
    out_h = offs_m // Wout
    out_w = offs_m % Wout
    iw = offs_m % kw
    ih = (offs_m // kw) % kh

    src_h = out_h * sh + ih * dh - pt
    src_w = out_w * sw + iw * dw - pl
    valid = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)
    sh_c = tl.where(valid, src_h, 0)
    sw_c = tl.where(valid, src_w, 0)

    base = (n * C + c) * (H * W)
    x = tl.load(X + base + sh_c * W + sw_c, mask=m_ok, other=0.0)
    x = tl.maximum(x, 0.0)
    x = tl.where(valid, x, 0.0)

    r = offs_m * C + c
    out_off = (n * (C * L) + r * L) + offs_m
    tl.store(OUT + out_off, x, mask=m_ok)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        N, C, H, W = x.shape
        ks = self.kernel_size
        if isinstance(ks, (tuple, list)):
            kh, kw = ks[0], ks[1]
        else:
            kh, kw = ks, ks
        dil = self.dilation
        if isinstance(dil, (tuple, list)):
            dh, dw = dil[0], dil[1]
        else:
            dh, dw = dil, dil
        pad = self.padding
        if isinstance(pad, (tuple, list)):
            if len(pad) == 4:
                pl, pt, pr, pb = pad
            else:
                pt = pb = pad[0]
                pl = pr = pad[1]
        else:
            pl = pr = pt = pb = pad
        st = self.stride
        if isinstance(st, (tuple, list)):
            sh, sw = st[0], st[1]
        else:
            sh, sw = st, st

        Hout = (H + pt + pb - dh * (kh - 1) - 1) // sh + 1
        Wout = (W + pl + pr - dw * (kw - 1) - 1) // sw + 1
        L = Hout * Wout
        M = C * kh * kw

        x2 = x.contiguous()
        out = torch.empty((N, M, L), device=x2.device, dtype=x2.dtype)

        BM = 128
        grid = (triton.cdiv(L, BM), C, N)
        _relu_unfold_kernel[grid](
            x2, out,
            C, H, W,
            Hout, Wout,
            kh, kw, L,
            dh, dw, pt, pl, sh, sw,
            BM=BM,
        )
        return out
