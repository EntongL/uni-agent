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
    SB, TB, NB,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_s = tl.program_id(2)

    h0 = (pid_s * SB) // NB
    w0 = (pid_s * SB) % NB * TB

    r = tl.arange(0, SB)
    h = h0 + r // NB
    w = w0 + (r % NB) * TB

    hi = h * KH
    wi = w * KW
    in_off = (pid_n * C + pid_c) * (H * W) + hi * W + wi
    out_off = (pid_n * C + pid_c) * (Hout * Wout) + h * Wout + w

    m = tl.full((SB,), float("-inf"), dtype=X.dtype.element_ty)
    for dh in tl.static_range(KH):
        for dw in tl.static_range(KW):
            vals = tl.load(X + in_off + dh * W + dw)
            m = tl.maximum(m, vals)

    if APPLY_LEAKY:
        m = tl.where(m < 0.0, 0.01 * m, m)
    if APPLY_ELU:
        m = tl.where(m >= 0.0, m, tl.exp(m) - 1.0)

    tl.store(OUT + out_off, m)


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

        TB = 16
        NB = Wout // TB
        SB = 16
        grid = (N, C, (Hout * Wout) // SB)
        _maxpool_leaky_elu_kernel[grid](
            x, out, C, H, W, Hout, Wout, KH, KW,
            1, 1, SB, TB, NB,
        )
        return out
