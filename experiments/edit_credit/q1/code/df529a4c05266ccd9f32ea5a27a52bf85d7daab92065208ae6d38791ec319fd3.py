import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leaky_elu_kernel(
    X, OUT,
    C, H, W, Hout, Wout,
    KH, KW,
    BH, BW,
    APPLY_LEAKY, APPLY_ELU,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_hw = tl.program_id(2)

    nh = Hout // BH
    wo = (pid_hw % (Wout // BW)) * BW
    ho = (pid_hw // (Wout // BW)) * BH

    h0s = ho + tl.arange(0, BH)[:, None]
    w0s = wo + tl.arange(0, BW)[None, :]
    msk = (h0s < Hout) & (w0s < Wout)

    base = (pid_n * C + pid_c) * (H * W) + (h0s * KH) * W + (w0s * KW)
    m = tl.full((BH, BW), float("-inf"), dtype=X.dtype.element_ty)
    for t in range(KH * KW):
        dh = t // KW
        dw = t % KW
        v = tl.load(X + base + dh * W + dw, mask=msk, other=float("-inf"))
        m = tl.maximum(m, v)

    if APPLY_LEAKY:
        m = tl.where(m < 0.0, 0.01 * m, m)
    if APPLY_ELU:
        m = tl.where(m >= 0.0, m, tl.exp(m) - 1.0)

    obase = (pid_n * C + pid_c) * (Hout * Wout) + h0s * Wout + w0s
    tl.store(OUT + obase, m, mask=msk)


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

        BH = 2
        BW = 8
        nHW = (Hout // BH) * (Wout // BW)
        grid = (N, C, nHW)
        _maxpool_leaky_elu_kernel[grid](
            x, out, C, H, W, Hout, Wout, KH, KW,
            BH=BH, BW=BW,
            APPLY_LEAKY=1, APPLY_ELU=1,
        )
        return out
