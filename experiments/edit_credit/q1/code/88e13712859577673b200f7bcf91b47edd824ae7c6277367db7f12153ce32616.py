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
# _apply_kernel: one CTA per (c, hw) where hw is a contiguous slice of the (h,w) grid (kept
#   under 65535 programs); loops the b axis by TILE, streaming x through the (c, h, w) plane.
#   Batch statistics are reduced per tile to scalar sum / sum-of-squares and folded into the
#   running (mean, M2) with the numerically stable online-Welford merge, so every loop-carried
#   accumulator stays a scalar.  The affine output is written in a second pass and the running
#   stats are updated exactly as torch train-mode BatchNorm3d.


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
    off = tl.arange(0, TILE)

    # Scalar Welford accumulators; the tile reduction keeps each merge scalar so the
    # loop-carried variable type is constant across iterations.
    count = 0.0
    mean = 0.0
    M2 = 0.0

    for tile in tl.range(0, B, TILE):
        bsrc = tile + off
        bmask = bsrc < B
        lin = bsrc * (C * HWD) + (c * HWD + hw * D)
        v = tl.load(x + lin, mask=bmask, other=0.0)

        n_t = tl.sum(bmask.to(tl.float32))
        s_t = tl.sum(v)
        s2_t = tl.sum(v * v)

        # sequential online-Welford merge of the running (count, mean, M2) with tile stats
        delta = s_t / n_t - mean
        n_new = count + n_t
        mean = mean + (delta * n_t) / n_new
        M2 = M2 + (s2_t - 2.0 * s_t * mean) + (n_t * count / n_new) * delta * delta
        count = n_new

    var = M2 / count
    rstd = tl.rsqrt(var + eps)
    a = tl.load(g + c) * rstd
    bb = tl.load(b + c) - mean * a

    for tile in tl.range(0, B, TILE):
        bsrc = tile + off
        bmask = bsrc < B
        lin = bsrc * (C * HWD) + (c * HWD + hw * D)
        v = tl.load(x + lin, mask=bmask)
        o = v * a + bb
        tl.store(x + lin, o, mask=bmask)

    # torch train-mode running stats (same expression as the reference BatchNorm3d)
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

        # apply grid: C * R2 programs, R2 = cdiv(HW, per2) with per2 >= 1 -> C*R2 <= 65535
        R2 = triton.cdiv(HW, max(1, 65535 // C))

        # leading cyclic shift (reference's own roll) onto a scratch buffer
        y = torch.empty_like(x)
        _roll_kernel[(C, R)](x, y, B, C, H, W, D, s, HWD, TILE=TILE_R)

        # fused batch-normalization (online-Welford stats + affine) over the shifted buffer
        _apply_kernel[(C, R2)](
            y, running_mean, running_var, gamma, beta,
            B, C, H, W, D, HWD,
            eps, momentum,
            TILE=TILE,
        )
        return y
