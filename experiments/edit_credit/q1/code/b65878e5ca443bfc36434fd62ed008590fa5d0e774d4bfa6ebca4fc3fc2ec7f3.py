import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    X, Y,
    C, H, W, Hout, Wout,
    KHD: tl.constexpr, KWD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One Triton program per (batch, channel, output-row). Loops output cols."""
    pid = tl.program_id(0)
    total = tl.num_programs(0)
    Woutp = tl.cdiv(Wout, BLOCK_N)
    CH = C * Hout

    for it in range(pid, total, total):
        r = it % CH
        b = it // CH
        c = r // Hout
        i = r % Hout

        base = (b * C + c) * H * W

        h0 = i * KHD
        h0l = tl.load(X + base + h0 * W)

        j0 = 0
        while j0 < Wout:
            jend = tl.minimum(j0 + BLOCK_N, Wout)
            j = j0 + tl.arange(0, BLOCK_N)
            w0 = j * KWD

            m = h0l
            m = tl.maximum(m, tl.load(X + base + (h0 + 1) * W + w0))
            m = tl.maximum(m, tl.load(X + base + (h0 + 2) * W + w0))
            m = tl.maximum(m, tl.load(X + base + (h0 + 3) * W + w0))
            m = tl.maximum(m, tl.load(X + base + (h0 + 4) * W + w0))

            m = tl.where(m >= 0.0, m, m * 0.01)
            m = tl.where(m < 0.0, m + 1.0, tl.exp(m))

            mask = (j < Wout) & (j < jend)
            ty = b * C * Hout * Wout + c * Hout * Wout + i * Wout + j
            tl.store(Y + ty, m, mask=mask)
            j0 += BLOCK_N


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.kh = int(kernel_size[0])
            self.kw = int(kernel_size[1])
        else:
            self.kh = int(kernel_size)
            self.kw = int(kernel_size)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        Hout = (H - self.kh) // self.kh + 1
        Wout = (W - self.kw) // self.kw + 1

        y = torch.empty((B, C, Hout, Wout), dtype=x.dtype, device=x.device)

        BLOCK_N = 16
        Woutp = triton.cdiv(Wout, BLOCK_N)
        grid = (B * C * Hout * Woutp,)

        _maxpool_leakyrelu_elu_kernel[grid](
            x, y,
            C, H, W, Hout, Wout,
            KHD=self.kh, KWD=self.kw,
            BLOCK_N=BLOCK_N,
        )
        return y
