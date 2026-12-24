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
    BLOCK_H, BLOCK_W,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W

    hi = h0 * KH + tl.arange(0, BLOCK_H)[:, None]
    wi = w0 * KW + tl.arange(0, BLOCK_W)[None, :]

    in_off = (pid_n * C + pid_c) * (H * W) + hi * W + wi
    mask = (hi < Hout * KH) & (wi < Wout * KW)

    m = tl.full((BLOCK_H, BLOCK_W), float("-inf"), dtype=X.dtype.element_ty)
    for dh in tl.static_range(KH):
        for dw in tl.static_range(KW):
            ptr = X + in_off + dh * W + dw
            vals = tl.load(ptr, mask=mask, other=float("-inf"))
            m = tl.maximum(m, vals)

    if APPLY_LEAKY:
        m = tl.where(m < 0.0, 0.01 * m, m)
    if APPLY_ELU:
        m = tl.where(m >= 0.0, m, tl.exp(m) - 1.0)

    out_off = (pid_n * C + pid_c) * (Hout * Wout) + (h0 + tl.arange(0, BLOCK_H)[:, None]) * Wout \
        + (w0 + tl.arange(0, BLOCK_W)[None, :])
    tl.store(OUT + out_off, m, mask=mask)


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

        BLOCK_H = 8
        BLOCK_W = 8
        grid = (N, C, (Hout + BLOCK_H - 1) // BLOCK_H, (Wout + BLOCK_W - 1) // BLOCK_W)
        _maxpool_leaky_elu_kernel[grid](
            x, out, C, H, W, Hout, Wout, KH, KW,
            1, 1, BLOCK_H, BLOCK_W,
        )
        return out
