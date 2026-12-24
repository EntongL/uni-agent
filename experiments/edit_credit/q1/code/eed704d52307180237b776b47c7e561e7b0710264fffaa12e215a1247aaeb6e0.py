import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leaky_elu(
    X, OUT,
    N, C, H, W, Hout, Wout,
    KH, KW,
    TH: tl.constexpr, TW: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)

    n = pid_n
    c = pid_c
    inbase = (n * C + c) * (H * W)
    outbase = (n * C + c) * (Hout * Wout)

    for k in tl.range(0, KH * KW):
        dh = k // KW
        dw = k % KW
        for i in tl.range(0, TH):
            ho = pid_hw * TH + i
            hi = ho * KH + dh
            for j in tl.range(0, TW):
                wo = j
                wi = wo * KW + dw
                # contiguous 16B input slice (stride-1) -> 256B per load
                off = tl.arange(0, 16)
                inptr = X + inbase + hi * W + (wi * 16 + off)
                imask = (wi * 16 + off) < W
                vals = tl.load(inptr, mask=imask, other=float("-inf"))
                m = tl.max(vals)
                # contiguous 16B output slice (stride-1) -> 256B per store
                optr = OUT + outbase + ho * Wout + (wo * 16 + off)
                tl.store(optr, m, mask=imask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        N, C, H, W = x.shape
        KH, KW = self.kernel_size
        Hout = H // KH
        Wout = W // KW
        out = torch.empty((N, C, Hout, Wout), dtype=x.dtype, device=x.device)

        TH = 4
        TW = Wout // 16
        nHW = Hout // TH * TW
        grid = (N, C, nHW)
        _maxpool_leaky_elu[grid](
            x, out, N, C, H, W, Hout, Wout, KH, KW,
            TH=TH, TW=TW,
        )
        return out
