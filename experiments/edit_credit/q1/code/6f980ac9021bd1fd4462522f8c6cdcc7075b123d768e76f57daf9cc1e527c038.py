import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(X, OUT,
                        B, C, H, W,
                        K, d, p, s,
                        LH, LW, L,
                        KKW: tl.constexpr,
                        LH_LW: tl.constexpr,
                        NCC: tl.constexpr, CB: tl.constexpr):
    # 3-axis grid (axis must be 0/1/2):
    #   axis0 = pid_b (B), axis1 = pid_kh (K), axis2 = flat kw/lh/lw tile (K*K*LH*LW)
    # pid2 is split into kw / lh / lw; LH_LW = LH*LW is a compile-time constant.
    pid_b = tl.program_id(0)
    pid_kh = tl.program_id(1)
    pid2 = tl.program_id(2)

    pid_kw = pid2 // LH_LW
    rem = pid2 % LH_LW
    pid_lh = rem // LW
    pid_lw = rem % LW

    src_h = pid_lh * s + pid_kh * d - p
    src_w = pid_lw * s + pid_kw * d - p
    valid = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)

    l = pid_lh * LW + pid_lw
    xbase = pid_b * C * H * W + src_h * W + src_w
    obase = pid_b * (C * K * K) * L + (pid_kh * K + pid_kw) * C * L + l

    cvec = tl.arange(0, CB)
    for cc in tl.static_range(NCC):
        c0 = cc * CB
        c = c0 + cvec
        m = valid & (c < C)
        val = tl.load(X + xbase + c * H * W, mask=m)
        val = tl.maximum(val, 0.0)
        tl.store(OUT + obase + c * L, val, mask=m)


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

        CB = 16
        NCC = (C + CB - 1) // CB
        KKW = K * K
        LH_LW = LH * LW
        grid = (B, K, KKW * LH_LW)
        _relu_unfold_kernel[grid](x, out, B, C, H, W, K, d, p, s, LH, LW, L,
                                  KKW=KKW, LH_LW=LH_LW, NCC=NCC, CB=CB)
        return out
