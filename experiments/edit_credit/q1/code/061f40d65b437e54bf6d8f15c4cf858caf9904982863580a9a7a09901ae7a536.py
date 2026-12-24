import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    X, OUT,
    KH, KW,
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

    rbase = tl.arange(0, KH)
    cbase = tl.arange(0, KW)

    mh = (xh + rbase[:, None]) < H
    mw = (xw + cbase[None, :]) < W
    mask = mh & mw

    ptrs = base + (xh + rbase[:, None]) * W + (xw + cbase[None, :])
    val = tl.load(ptrs, mask=mask, other=float("-inf"))

    # LeakyReLU(0.01): m = clamp(val, min=0)
    m = tl.maximum(val, 0.0)
    mmax = tl.max(m)

    # ELU(1.0, alpha=1.0)
    pos = tl.maximum(mmax, 0.0)
    neg = tl.exp(mmax) - 1.0
    res = tl.where(mmax > 0.0, pos, neg)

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
        OH = H - KH + 1
        OW = W - KW + 1
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)
        total = B * C * OH * OW
        _maxpool_leakyrelu_elu_kernel[(total,)](
            x, out, KH, KW, B, C, H, W, OH, OW
        )
        return out
