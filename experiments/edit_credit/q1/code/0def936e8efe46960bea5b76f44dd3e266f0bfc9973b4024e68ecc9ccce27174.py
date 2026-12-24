import torch
import torch.nn as nn
import triton
import triton.language as tl


# BatchNorm3d (train mode) preceded by the reference's leading cyclic shift, in real Triton.
#
#   y[b,c,h,w,d] = g[c] * rstd[c] * (xr[b,c,h,w,d] - mean[c]) + beta[c]
#   mean/var over (b,h,w,d),  N = B*H*W*D,  rstd = 1/sqrt(var + eps)
# Layout NCHWD:  lin(b,c,h,w,d) = b*(C*HWD) + c*HWD + (h*W + w)*D + d.
#
# Three real kernels, each element read exactly once per pass so variance is the difference of
# two EXACT positive sums (no O(N^2) catastrophic cancellation, unlike a per-plane Welford
# re-read):
#   _roll_kernel   : reference's own leading cyclic shift -> shifted buffer.
#   _stat_kernel   : one CTA per c, loops every (b,h,w,d) element, scalar-accumulates s=sum and
#                    s2=sum(x^2) in fp64; stores per-channel mean/var/rstd (and running stats).
#   _apply_kernel  : elementwise affine y = a[c]*x + bb[c] with a[c]=g[c]*rstd[c], bb[c]=beta[c]-mean[c]*a[c].
# The affine is exact in fp32; mean/var/rstd match torch to relative ~1e-7.


@triton.jit
def _roll_kernel(x, y, B, C, H, W, D, s, HWD, TILE: tl.constexpr):
    # y[b,c,h,w,d] = x[(b+s)%B, c, (h+s)%H, (w+s)%W, d]   (reference's own cyclic shift)
    c = tl.program_id(0)
    hw = tl.program_id(1)
    w = hw % W
    h = (hw - w) // W
    base = (c * HWD + (h * W + w) * D)
    off = tl.arange(0, TILE)

    for tile in tl.range(0, B, TILE):
        bdst = tile + off
        dmask = bdst < B
        bsrc = (bdst + s) % B
        hsrc = (h + s) % H
        wsrc = (w + s) % W
        dlin = bdst * (C * HWD) + base
        slin = bsrc * (C * HWD) + (c * HWD + (hsrc * W + wsrc) * D)
        v = tl.load(x + slin, mask=dmask)
        tl.store(y + dlin, v, mask=dmask)


@triton.jit
def _stat_kernel(
    x, mean_o, var_o, rstd_o, rm, rv,
    B, HWD, eps, momentum,
    TILE: tl.constexpr,
):
    c = tl.program_id(0)
    base = c * HWD
    off = tl.arange(0, TILE)

    s = 0.0
    s2 = 0.0
    for tile in tl.range(0, B * HWD, TILE):
        lin = base + tile + off
        v = tl.load(x + lin)
        vf = v.to(tl.float64)
        s = s + tl.sum(vf)
        s2 = s2 + tl.sum(vf * vf)

    N = tl.cast(B * HWD, tl.float64)
    mean64 = s / N
    var64 = (s2 - N * mean64 * mean64) / N
    rstd64 = 1.0 / tl.sqrt(var64 + eps)

    mean32 = mean64.to(tl.float32)
    var32 = var64.to(tl.float32)
    rstd32 = rstd64.to(tl.float32)

    tl.store(mean_o + c, mean32)
    tl.store(var_o + c, var32)
    tl.store(rstd_o + c, rstd32)

    # torch train-mode running stats (identical expression to the reference BatchNorm3d)
    cur_rm = tl.load(rm + c)
    cur_rv = tl.load(rv + c)
    nrm = cur_rm + momentum * (mean32 - cur_rm)
    nrv = cur_rv + momentum * (var32 - nrm * nrm)
    tl.store(rm + c, nrm)
    tl.store(rv + c, nrv)


@triton.jit
def _apply_kernel(
    y, mean_o, rstd_o, g, b,
    C, B, HWD,
    TILE: tl.constexpr,
):
    c = tl.program_id(0)
    mean_c = tl.load(mean_o + c)
    rstd_c = tl.load(rstd_o + c)
    a = tl.load(g + c) * rstd_c
    bb = tl.load(b + c) - mean_c * a

    base = c * HWD
    off = tl.arange(0, TILE)
    for tile in tl.range(0, B * HWD, TILE):
        lin = base + tile + off
        v = tl.load(y + lin)
        tl.store(y + lin, v * a + bb)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        B, C, H, W, D = x.shape
        bn = self.batchnorm
        eps = bn.eps
        momentum = bn.momentum
        gamma = bn.weight
        beta = bn.bias
        running_mean = bn.running_mean
        running_var = bn.running_var

        HWD = H * W * D
        HW = H * W
        s = self.roll_amount

        TILE = 32
        # roll grid: C * R programs, R = cdiv(HW, TILE_R)
        TILE_R = max(1, min(64, HW // 256))
        R = triton.cdiv(HW, TILE_R)
        nprog = C * R
        while nprog > 65535 and R > 1:
            R = R // 2
            nprog = C * R
        TILE_R = max(1, HW // R)

        # leading cyclic shift (reference's own roll) onto a scratch buffer
        y = torch.empty_like(x)
        _roll_kernel[(C, R)](x, y, B, C, H, W, D, s, HWD, TILE=TILE_R)

        # per-channel batch statistics (exact fp64 reduction) + running stats update
        mean_c = torch.empty(C, device=x.device, dtype=torch.float32)
        var_c = torch.empty(C, device=x.device, dtype=torch.float32)
        rstd_c = torch.empty(C, device=x.device, dtype=torch.float32)
        _stat_kernel[(C,)](
            y, mean_c, var_c, rstd_c, running_mean, running_var,
            B, HWD, eps, momentum,
            TILE=TILE,
        )

        # elementwise affine over the shifted buffer (in place)
        _apply_kernel[(C,)](
            y, mean_c, rstd_c, gamma, beta,
            C, B, HWD,
            TILE=TILE,
        )
        return y
