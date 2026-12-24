import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(X, OUT,
                        B, C, H, W,
                        K, d, p, s,
                        LH, LW, L,
                        NCC, CB: tl.constexpr):
    # grid: (b, lh, lw)  all <= 65535.
    # Loop channels in CB-wide tiles; for each tile loop all (kh,kw) window
    # positions. Fully shape-generic; no masking required.
    pid_b = tl.program_id(0)
    pid_lh = tl.program_id(1)
    pid_lw = tl.program_id(2)

    cvec = tl.arange(0, CB)
    base_b = pid_b * C * H * W
    outb = pid_b * (C * K * K) * L

    for cc in tl.static_range(NCC):
        c0 = cc * CB
        for j in range(K * K):
            kh = j // K
            kw = j % K
            sh = pid_lh * s + kh * d - p
            sw = pid_lw * s + kw * d - p
            l = pid_lh * LW + pid_lw
            xptr = base_b + (c0 + cvec) * H * W + sh * W + sw
            val = tl.load(X + xptr)
            val = tl.maximum(val, 0.0)
            row = (kh * K + kw) * C + (c0 + cvec)
            oaddr = outb + row * L + l
            tl.store(OUT + oaddr, val)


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
        grid = (B, LH, LW)
        _relu_unfold_kernel[grid](x, out, B, C, H, W, K, d, p, s, LH, LW, L,
                                  NCC=NCC, CB=CB)
        return out
