import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leaky_elu(
    X, OUT,
    N, C, H, W, Hout, Wout,
    KH, KW,
    BH: tl.constexpr, BW: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    h = pid_h * BH + tl.arange(0, BH)
    w = pid_w * BW + tl.arange(0, BW)
    inbase = (pid_n * C + pid_c) * (H * W)

    acc = tl.full((BH, BW), float("-inf"), dtype=tl.float32)
    for dh in tl.range(0, KH):
        for dw in tl.range(0, KW):
            rows = h * KH + dh
            cols = w * KW + dw
            valid = (rows < H) & (cols < W)
            ptr = X + inbase + rows[:, None] * W + cols[None, :]
            vals = tl.load(ptr, mask=valid[:, None], other=float("-inf"))
            acc = tl.maximum(acc, tl.max(vals, 1)[:, None])

    lr = tl.where(acc < 0.0, 0.01 * acc, acc)
    elu = tl.where(lr > 0.0, lr, tl.exp(lr) - 1.0)

    outbase = (pid_n * C + pid_c) * (Hout * Wout)
    outptr = OUT + outbase + h[:, None] * Wout + w[None, :]
    omask = (h[:, None] < Hout) & (w[None, :] < Wout)
    tl.store(outptr, elu, mask=omask)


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

        BH, BW = 16, 16
        grid = (N, C, (Hout + BH - 1) // BH, (Wout + BW - 1) // BW)
        _maxpool_leaky_elu[grid](
            x, out, N, C, H, W, Hout, Wout, KH, KW,
            BH=BH, BW=BW,
        )
        return out
