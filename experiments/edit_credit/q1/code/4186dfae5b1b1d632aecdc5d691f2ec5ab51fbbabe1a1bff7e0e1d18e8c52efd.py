import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(X, OUT,
                        B, C, H, W,
                        K, d, p, s,
                        LH, LW,
                        NBKW, NCC,
                        CBLK: tl.constexpr):
    pid0 = tl.program_id(0)
    pid_lh = tl.program_id(1)
    pid_lw = tl.program_id(2)

    # decode pid0 -> b, kh, kw
    t = pid0 % NBKW
    pid_kw = t
    u = pid0 // NBKW
    pid_kh = u % K
    pid_b = u // K

    # decode pid_lh,lw into (lh, lw, cc)
    # axis1 = lh * NCC + cc, axis2 = lw
    cc = pid_lh % NCC
    pid_lh = pid_lh // NCC
    pid_lw = pid_lw

    c = cc * CBLK + tl.arange(0, CBLK)

    src_h = pid_lh * s + pid_kh * d - p
    src_w = pid_lw * s + pid_kw * d - p
    valid = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)

    base_b = pid_b * C * H * W
    addr = base_b + c * H * W + src_h * W + src_w
    vals = tl.load(X + addr, mask=valid)
    vals = tl.maximum(vals, 0.0)

    l = pid_lh * LW + pid_lw
    row = (pid_kh * K + pid_kw) * C + c
    oaddr = pid_b * (C * K * K) * (LH * LW) + row * (LH * LW) + l
    tl.store(OUT + oaddr, vals, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.kernel_size
        d = self.dilation
        p = self.padding
        s = self.stride
        LH = (H + 2 * p - d * (K - 1) - 1) // s + 1
        LW = (W + 2 * p - d * (K - 1) - 1) // s + 1
        L = LH * LW
        out = torch.empty((B, C * K * K, L), dtype=x.dtype, device=x.device)

        CBLK = 16
        assert C % CBLK == 0
        NCC = C // CBLK
        NBKW = K * K
        grid = (B * K * K, LH * NCC, LW)
        _relu_unfold_kernel[grid](x, out, B, C, H, W, K, d, p, s, LH, LW,
                                  NBKW=NBKW, NCC=NCC, CBLK=CBLK)
        return out
