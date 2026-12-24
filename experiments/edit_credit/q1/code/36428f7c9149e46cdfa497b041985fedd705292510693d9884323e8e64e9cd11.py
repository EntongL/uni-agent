import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(X, OUT,
                        C, H, W,
                        K, d, p, s,
                        LH, LW, L,
                        NSB, NCC,
                        CB: tl.constexpr, SB: tl.constexpr,
                        NCB: tl.constexpr, NSB_T: tl.constexpr):
    # pid0 -> b, kh, kw
    pid0 = tl.program_id(0)
    t = pid0 % (K * K)
    pid_kw = t % K
    pid_kh = t // K
    pid_b = pid0 // (K * K)

    # pid1 -> c-chunk cc, sb
    pid1 = tl.program_id(1)
    sb = pid1 % NSB_T
    cc = pid1 // NSB_T

    # pid2 -> lh, lw
    pid2 = tl.program_id(2)
    lw = pid2 % LW
    lh = pid2 // LW

    c = cc * CB + tl.arange(0, CB)
    sbw = sb * SB + tl.arange(0, SB)

    src_h = lh * s + pid_kh * d - p
    src_w = lw * s + pid_kw * d - p + sbw  # [SB]
    vh = (src_h >= 0) & (src_h < H)
    vw = (src_w >= 0) & (src_w < W)

    base_b = pid_b * C * H * W
    # x[b, c, src_h, src_w]: shape [CB, SB]
    addr = (base_b + c[:, None] * H * W + src_h * W) + src_w[None, :]
    vals = tl.load(X + addr, mask=vh[:, None] & vw[None, :])
    vals = tl.maximum(vals, 0.0)

    l = lh * LW + lw + sbw  # [SB]
    row = (pid_kh * K + pid_kw) * C + c  # [CB]
    # out[b, row, l]: shape [CB, SB]
    oaddr = (pid_b * (C * K * K) + row[:, None]) * L + l[None, :]
    tl.store(OUT + oaddr, vals, mask=vh[:, None] & vw[None, :])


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

        CB = 8
        SB = 16
        assert C % CB == 0
        assert LW % SB == 0
        NCC = C // CB
        NSB_T = LW // SB
        d0 = B * K * K
        d1 = NCC * NSB_T
        d2 = LH * LW
        grid = (d0, d1, d2)
        _relu_unfold_kernel[grid](x, out, C, H, W, K, d, p, s, LH, LW, L,
                                  NSB=NSB_T, NCC=NCC,
                                  CB=CB, SB=SB, NCB=NCC, NSB_T=NSB_T)
        return out
