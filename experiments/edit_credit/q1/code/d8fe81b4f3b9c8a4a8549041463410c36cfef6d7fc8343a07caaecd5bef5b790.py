import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leaky_elu_kernel(
    X, OUT,
    C, H, W, Hout, Wout,
    KH, KW,
    APPLY_LEAKY, APPLY_ELU,
    TW,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)
    ho = pid_hw // TW
    wo = pid_hw % TW

    in_base = (pid_n * C + pid_c) * (H * W) + (ho * KH) * W + (wo * KW)
    out_base = (pid_n * C + pid_c) * (Hout * Wout) + ho * Wout + wo * KW

    for dh in tl.range(0, KH):
        for dw in tl.range(0, KW):
            off = tl.arange(0, 16)
            imask = off < KW
            inptr = X + in_base + dh * W + (dw + off)
            vals = tl.load(inptr, mask=imask, other=float("-inf"))
            m = tl.max(vals)
            if APPLY_LEAKY:
                m = tl.where(m < 0.0, 0.01 * m, m)
            if APPLY_ELU:
                m = tl.where(m >= 0.0, m, tl.exp(m) - 1.0)
            optr = OUT + out_base + dh * Wout + (dw + off)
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

        TW = Wout // KW
        nHW = Hout * TW
        grid = (N, C, nHW)
        _maxpool_leaky_elu_kernel[grid](
            x, out, C, H, W, Hout, Wout, KH, KW,
            APPLY_LEAKY=1, APPLY_ELU=1, TW=TW,
        )
        return out
