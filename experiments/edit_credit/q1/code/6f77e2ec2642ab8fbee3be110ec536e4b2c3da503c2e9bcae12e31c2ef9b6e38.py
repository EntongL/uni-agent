import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    X, OUT,
    B, C, H, W, OH, OW,
    KH: tl.constexpr, KW: tl.constexpr,
    KHP: tl.constexpr, KWP: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    rp = tl.arange(0, KHP)
    cp = tl.arange(0, KWP)
    win_h = rp[:, None]
    win_w = cp[None, :]
    in_h = win_h < KH
    in_w = win_w < KW

    N = B * C * OH * OW
    for idx in tl.range(pid, N, npg):
        o = idx % OW
        t = idx // OW
        r = t % OH
        t = t // OH
        c = t % C
        b = t // C

        xh = r * KH
        xw = o * KW
        base = (b * C + c) * H * W + xh * W + xw

        mh = (xh + win_h) < H
        mw = (xw + win_w) < W
        mask = mh & mw & in_h & in_w
        ptrs = base + win_h * W + win_w
        val = tl.load(X + ptrs, mask=mask, other=float("-inf"))
        m = tl.max(val)

        # LeakyReLU(0.01)
        m = tl.where(m > 0.0, m, 0.01 * m)
        # ELU(1.0, alpha=1.0)
        res = tl.where(m > 0.0, m, tl.exp(m) - 1.0)

        optr = OUT + ((b * C + c) * OH + r) * OW + o
        tl.store(optr, res)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh, self.kw = kernel_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        KH, KW = self.kh, self.kw
        KHP = triton.next_power_of_2(KH)
        KWP = triton.next_power_of_2(KW)
        # MaxPool2d default stride = kernel_size
        OH = (H - KH) // KH + 1
        OW = (W - KW) // KW + 1
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)
        _maxpool_leakyrelu_elu_kernel[(256,)](
            x, out, B, C, H, W, OH, OW, KH, KW, KHP, KWP
        )
        return out
