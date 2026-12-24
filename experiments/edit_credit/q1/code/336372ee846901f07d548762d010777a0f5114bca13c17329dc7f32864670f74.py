import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    X, OUT,
    KH, KW, KHP, KWP,
    B, C, H, W, OH, OW,
):
    pid = tl.program_id(0)
    o = pid % OW
    r = (pid // OW) % OH
    c = (pid // (OW * OH)) % C
    b = pid // (OW * OH * C)

    xh = r * KH
    xw = o * KW

    base = X + (b * C + c) * H * W

    rp = tl.arange(0, KHP)
    cp = tl.arange(0, KWP)

    mh = (xh + rp[:, None]) < H
    mw = (xw + cp[None, :]) < W
    in_h = rp[:, None] < KH
    in_w = cp[None, :] < KW
    mask = mh & mw & in_h & in_w

    ptrs = base + (xh + rp[:, None]) * W + (xw + cp[None, :])
    val = tl.load(ptrs, mask=mask, other=float("-inf"))

    # LeakyReLU(0.01): clamp negative to 0.01*val, positive unchanged
    pos = tl.maximum(val, 0.0)
    neg = 0.01 * val
    m = tl.where(val > 0.0, pos, neg)
    mmax = tl.max(m)

    # ELU(1.0, alpha=1.0)
    epos = tl.maximum(mmax, 0.0)
    eneg = tl.exp(mmax) - 1.0
    res = tl.where(mmax > 0.0, epos, eneg)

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
        OH = H - KH + 1
        OW = W - KW + 1
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)
        total = B * C * OH * OW
        _maxpool_leakyrelu_elu_kernel[(total,)](
            x, out, KH, KW, KHP, KWP, B, C, H, W, OH, OW
        )
        return out
