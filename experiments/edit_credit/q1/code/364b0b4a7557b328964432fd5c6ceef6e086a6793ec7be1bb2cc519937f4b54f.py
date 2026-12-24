import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused BatchNorm3d (train mode) preceded by the reference's leading cyclic shift.
#
#   y[b,c,h,w,d] = g[c] * rstd[c] * (xr[b,c,h,w,d] - mean[c]) + beta[c]
#   mean/var over (b,h,w,d),  N = B*H*W*D,  rstd = 1/sqrt(var + eps)
# Layout NCHWD:  lin(b,c,h,w,d) = b*(C*HWD) + c*HWD + (h*W + w)*D + d.
#
# _roll_kernel:  copies the reference's leading cyclic shift onto a scratch buffer so that
#   _apply_kernel consumes exactly the reference's batch-normalization input.
# _apply_kernel: one CTA per (c, h, w); loops the b axis by TILE, streaming x through the
#   (c, h, w) plane.  Batch statistics are accumulated with the numerically stable
#   online-Welford update, then the affine output is written in a second pass.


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
def _apply_kernel(
    x, rm, rv, g, b,
    B, C, H, W, D, HWD,
    eps, momentum,
    TILE: tl.constexpr,
):
    c = tl.program_id(0)
    hw = tl.program_id(1)
    w = hw % W
    h = (hw - w) // W

    base = (c * HWD + (h * W + w) * D)
    off = tl.arange(0, TILE)

    mean = 0.0
    M2 = 0.0
    count = 0.0

    for tile in tl.range(0, B, TILE):
        bsrc = tile + off
        bmask = bsrc < B
        lin = bsrc * (C * HWD) + base
        v = tl.load(x + lin, mask=bmask)
        v = tl.where(bmask, v, 0.0)

        n1 = count + 1.0
        delta = v - mean
        mean = mean + delta / n1
        M2 = M2 + delta * (v - mean)
        count = n1

    var = M2 / count
    rstd = tl.rsqrt(var + eps)
    a = tl.load(g + c) * rstd
    bb = tl.load(b + c) - mean * a

    for tile in tl.range(0, B, TILE):
        bsrc = tile + off
        bmask = bsrc < B
        lin = bsrc * (C * HWD) + base
        v = tl.load(x + lin, mask=bmask)
        o = v * a + bb
        tl.store(x + lin, o, mask=bmask)

    cur_rm = tl.load(rm + c)
    cur_rv = tl.load(rv + c)
    nrm = cur_rm + momentum * (mean - cur_rm)
    nrv = cur_rv + momentum * (var - nrm * nrm)
    tl.store(rm + c, nrm)
    tl.store(rv + c, nrv)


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
        s = self.roll_amount

        TILE = 32
        HW = H * W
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

        # fused batch-normalization (online-Welford stats + affine) over the shifted buffer
        _apply_kernel[(C, HW)](
            y, running_mean, running_var, gamma, beta,
            B, C, H, W, D, HWD,
            eps, momentum,
            TILE=TILE,
        )
        return y
