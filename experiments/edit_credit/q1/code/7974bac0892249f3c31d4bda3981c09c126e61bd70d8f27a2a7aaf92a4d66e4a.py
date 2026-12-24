import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused Triton operator: ZeroPad2d followed by LayerNorm over the full spatial
# dimension.  The reference transposes to (N, Wp, Hp, C) before LayerNorm(C), so
# the normalized reduction spans the whole C*Hp*Wp spatial region; the pad border
# is zero and contributes exactly 0 to the mean/variance sums.
#
# nn.ZeroPad2d's padding tuple is (left, right, top, bottom) = (W_l, W_r, H_t, H_b)
# for a (N, C, H, W) input, so padding[0],padding[1] pad the W (last) dim and
# padding[2],padding[3] pad the H dim.
#
# Two fp32 passes, one program per (n, c, ph) row covering the full last dim (Wp):
#   pass A accumulates the full-row mean/variance (cancellation-free in fp32, so no
#     NaN), stored as (mean, rstd) per row;
#   pass B reloads the row, reads back (mean, rstd) and applies out = (x-mean)*rstd*w+b.
# The whole computation stays in fp32 (the BiSheng HIR backend rejects fp64 casts).
@triton.jit
def _ln_passA_kernel(
    X, STAT,
    N, C, H, Wd, Hp, Wp, M,
    pad_l, pad_r, pad_t, pad_b,
    eps,
    BLOCK_W: tl.constexpr,
):
    pos = tl.program_id(0)
    n = pos // (C * Hp)
    rem = pos % (C * Hp)
    c = rem // Hp
    ph = rem % Hp

    pw = tl.arange(0, BLOCK_W)
    h = ph - pad_t
    w = pw - pad_l
    src_ok = (h >= 0) & (h < H) & (w >= 0) & (w < Wd) & (pw < Wp)

    xidx = ((n * C + c) * H + h) * Wd + w
    x = tl.load(X + xidx, mask=src_ok, other=0.0)

    mean = tl.sum(x, 0) / M
    var = (tl.sum(x * x, 0) / M) - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    srow = pos * 2
    tl.store(STAT + srow, mean)
    tl.store(STAT + srow + 1, rstd)


@triton.jit
def _ln_passB_kernel(
    X, Y, W, B, STAT,
    N, C, H, Wd, Hp, Wp, M,
    pad_l, pad_r, pad_t, pad_b,
    BLOCK_W: tl.constexpr,
):
    pos = tl.program_id(0)
    n = pos // (C * Hp)
    rem = pos % (C * Hp)
    c = rem // Hp
    ph = rem % Hp

    pw = tl.arange(0, BLOCK_W)
    h = ph - pad_t
    w = pw - pad_l
    src_ok = (h >= 0) & (h < H) & (w >= 0) & (w < Wd) & (pw < Wp)

    xidx = ((n * C + c) * H + h) * Wd + w
    x = tl.load(X + xidx, mask=src_ok, other=0.0)

    srow = pos * 2
    mean = tl.load(STAT + srow)
    rstd = tl.load(STAT + srow + 1)

    wn = tl.load(W + c)
    bn = tl.load(B + c)
    out = (x - mean) * rstd * wn + bn

    yidx = ((n * C + c) * Hp + ph) * Wp + pw
    tl.store(Y + yidx, out, mask=(pw < Wp))


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)
        self.C = num_channels
        # nn.ZeroPad2d: (left, right, top, bottom) = (W_l, W_r, H_t, H_b)
        self.pad_l = padding[0]   # left   -> W dim
        self.pad_r = padding[1]   # right  -> W dim
        self.pad_t = padding[2]   # top    -> H dim
        self.pad_b = padding[3]   # bottom -> H dim
        self.eps = self.layer_norm.eps

    def forward(self, x):
        N, C, H, Wd = x.shape
        Hp = H + self.pad_t + self.pad_b
        Wp = Wd + self.pad_l + self.pad_r
        M = C * Hp * Wp
        y = torch.empty((N, C, Hp, Wp), dtype=x.dtype, device=x.device)
        w = self.layer_norm.weight
        b = self.layer_norm.bias
        stat = torch.empty(N * C * Hp * 2, dtype=x.dtype, device=x.device)

        grid = (N * C * Hp,)
        _ln_passA_kernel[grid](
            x, stat,
            N, C, H, Wd, Hp, Wp, M,
            self.pad_l, self.pad_r, self.pad_t, self.pad_b,
            self.eps,
            BLOCK_W=Wp,
        )
        _ln_passB_kernel[grid](
            x, y, w, b, stat,
            N, C, H, Wd, Hp, Wp, M,
            self.pad_l, self.pad_r, self.pad_t, self.pad_b,
            BLOCK_W=Wp,
        )
        return y
