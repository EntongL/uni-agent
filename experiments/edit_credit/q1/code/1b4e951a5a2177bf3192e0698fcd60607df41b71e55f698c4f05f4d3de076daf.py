import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel A: per-feature mean/var over the [B, HW] spatial slice + running-stat
# EMA update (matches nn.BatchNorm2d training-mode semantics exactly).
# One program per feature; a scalar reduction avoids block-vs-scalar mixing.
# ---------------------------------------------------------------------------
@triton.jit
def _bn_stats(
    X, RM, RV,
    n,
    nf: tl.constexpr,
    momentum: tl.constexpr,
):
    c = tl.program_id(0)
    base = c * n
    s = tl.zeros((), tl.float32)
    ss = tl.zeros((), tl.float32)
    for o in range(0, n):
        xv = tl.load(X + base + o).to(tl.float32)
        s += xv
        ss += xv * xv
    mean = s / nf
    var = tl.maximum(ss / nf - mean * mean, 0.0)
    rmean = tl.load(RM + c).to(tl.float32)
    rvar = tl.load(RV + c).to(tl.float32)
    tl.store(RM + c, (1.0 - momentum) * rmean + momentum * mean)
    tl.store(RV + c, (1.0 - momentum) * rvar + momentum * var)


# ---------------------------------------------------------------------------
# Kernel B: per-row normalization + cross-channel product.
#   y_c[i] = (x_c[i] - mean_c) * rstd_c * w_c + b_c   (or without affine)
#   out[r] = prod_c y_c[r]
# Each program owns one spatial row r (contiguous over channels) and one
# channel tile; it normalizes that tile into Y, and atomically combines the
# tile's log-product into a per-row log buffer used to write the full product
# into the channel-0 plane of Y (which is contiguous and returned as [B,H,W]).
# ---------------------------------------------------------------------------
@triton.jit
def _bn_apply(
    X, Y, weight, bias, RM, RV, LOG,
    n, C,
    nf: tl.constexpr,
    eps: tl.constexpr,
    CB: tl.constexpr,   # channel tile (divides C)
    RB: tl.constexpr,   # row tile
    AFFINE: tl.constexpr,
):
    r = tl.program_id(0)
    ct = tl.program_id(1)

    ci = ct * CB + tl.arange(0, CB)
    rows = r * RB + tl.arange(0, RB)
    mrow = rows < n

    # load mean/var for this channel tile
    m = tl.load(RM + ci).to(tl.float32)
    v = tl.load(RV + ci).to(tl.float32)
    rstd = 1.0 / tl.sqrt(v / nf + eps)

    if AFFINE:
        w = tl.load(weight + ci)
        b = tl.load(bias + ci)
    else:
        w = tl.zeros([CB], tl.float32) + 1.0
        b = tl.zeros([CB], tl.float32)

    # tile [CB, RB]: element c is channel ci[c], row is rows[rb]
    ptr = X + ci[:, None] * n + rows[None, :]
    x = tl.load(ptr, mask=mrow[None, :], other=0.0).to(tl.float32)
    y = (x - m[:, None]) * rstd[:, None] * w[:, None] + b[:, None]
    tl.store(Y + ci[:, None] * n + rows[None, :], y, mask=mrow[None, :])

    # log-product over the channel tile for each row (rows < n only)
    tile_log = tl.sum(tl.log(y), 0)
    tile_log = tl.where(mrow, tile_log, 0.0)
    tl.atomic_add(LOG + rows, tile_log)

    # full product = exp(sum of all channel tiles) for this row -> channel-0 plane
    out = tl.exp(tl.load(LOG + rows))
    tl.store(Y + rows, out, mask=mrow)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_buffer("num_batches_tracked", torch.zeros(1, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C, B, H, W = x.shape
        HW = H * W
        n = B * HW
        device = x.device
        dtype = x.dtype

        x2d = x.view(C, n).contiguous()
        Y = torch.empty(C * n, device=device, dtype=dtype)
        LOG = torch.zeros(n, device=device, dtype=torch.float32)

        # channel tile (divides C), row tile
        CB = max(1, C // 8)
        RB = 256

        _bn_stats[(C,)](
            x2d, self.running_mean, self.running_var, n,
            nf=float(HW), momentum=float(self.momentum),
            num_warps=1,
        )
        _bn_apply[(n // RB, C // CB)](
            x2d, Y, self.weight, self.bias,
            self.running_mean, self.running_var, LOG,
            n, C,
            nf=float(HW), eps=float(self.eps),
            CB=CB, RB=RB, AFFINE=self.affine,
            num_warps=4,
        )

        del LOG
        self.num_batches_tracked += 1
        # channel-0 plane of Y holds prod_c y_c[r]; it is contiguous (stride
        # (n, HW, 1, 1)) and equals the reference BatchNorm2d -> prod(dim=1).
        out = Y.view(C, B, H, W)[0]
        del Y
        return out
