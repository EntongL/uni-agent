import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stats_kernel(X, MEAN, RSTD,
                  nCHW, BN: tl.constexpr, LN_EPS):
    pid_b = tl.program_id(0)
    base = X + pid_b * nCHW
    offs = tl.arange(0, BN)
    acc1 = tl.zeros((BN,), dtype=X.dtype.element_ty)
    acc2 = tl.zeros((BN,), dtype=X.dtype.element_ty)
    # loop over the whole (C*H*W) plane of this batch in BN chunks
    for start in range(0, nCHW, BN):
        m = (start + offs) < nCHW
        v = tl.load(base + start + offs, mask=m, other=0.0)
        acc1 += v
        acc2 += v * v
    s1 = tl.sum(acc1)
    s2 = tl.sum(acc2)
    mean = s1 / nCHW
    var = s2 / nCHW - mean * mean
    rstd = 1.0 / tl.sqrt(var + LN_EPS)
    tl.store(MEAN + pid_b, mean)
    tl.store(RSTD + pid_b, rstd)


@triton.jit
def _apply_kernel(X, OUT, WEIGHT, BIAS, MEAN, RSTD,
                  C, H, W, HP, WP,
                  padL, padT,
                  nHW, nCHW,
                  BW: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_ch = tl.program_id(1)
    pid_w = tl.program_id(2)

    # fold (C, HP) into one linear axis: pid_ch = c*HP + h
    pid_c = pid_ch // HP
    pid_h = pid_ch % HP

    w = pid_w * BW + tl.arange(0, BW)
    wmask = w < WP

    src_c = pid_c
    src_h = pid_h - padT
    src_w = w - padL

    inb = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)
    m = wmask & inb

    mean = tl.load(MEAN + pid_b)
    rstd = tl.load(RSTD + pid_b)

    src_off = (pid_b * C + src_c) * nHW + src_h * W + src_w
    x = tl.load(X + src_off, mask=m, other=0.0)

    # weight/bias live in flattened (C*H*W) order: f = c*H*W + h*W + w
    feat = src_c * nHW + src_h * W + src_w
    wv = tl.load(WEIGHT + feat, mask=m, other=0.0)
    bv = tl.load(BIAS + feat, mask=m, other=0.0)

    y = (x - mean) * rstd * wv + bv
    y = tl.where(m, y, 0.0)

    out_off = (pid_b * C + pid_c) * HP * WP + pid_h * WP + w
    tl.store(OUT + out_off, y, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)
        self.C = num_channels
        self.padL = padding[0]
        self.padR = padding[1]
        self.padT = padding[2]
        self.padB = padding[3]
        self.eps = self.layer_norm.eps

    def forward(self, x):
        B, C, H, W = x.shape
        HP = H + self.padT + self.padB
        WP = W + self.padL + self.padR

        out = torch.empty((B, C, HP, WP), dtype=x.dtype, device=x.device)
        weight = self.layer_norm.weight
        bias = self.layer_norm.bias

        nHW = H * W
        nCHW = C * H * W

        mean = torch.empty((B,), dtype=x.dtype, device=x.device)
        rstd = torch.empty((B,), dtype=x.dtype, device=x.device)

        BN = 1024
        _stats_kernel[(B,)](x, mean, rstd, nCHW, BN=BN, LN_EPS=self.eps)

        BW = 32
        grid = (B, C * HP, triton.cdiv(WP, BW))
        _apply_kernel[grid](
            x, out, weight, bias, mean, rstd,
            C, H, W, HP, WP,
            self.padL, self.padT,
            nHW, nCHW,
            BW=BW,
        )
        return out
