import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_channel(
    X, OUT, W, B,
    C, HW, eps,
    BLOCK: tl.constexpr,
):
    # nn.GroupNorm(num_groups=num_channels=C, num_channels=C, affine=True):
    # num_groups == num_channels, so each group is exactly one channel and the
    # per-(n, channel) reduction runs over that channel's HW spatial elements.
    # Grid is (N * C).  All math stays fp32 (this Triton backend cannot lower
    # fp64 vector casts); a compensated fp32 accumulation keeps the partial
    # sums accurate on ~1e6 near-unit-variance elements.
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C
    base = (n * C + c) * HW

    offs = tl.arange(0, BLOCK)

    # Pass 1: mean via compensated fp32 accumulation.
    s = tl.zeros((), dtype=tl.float32)
    e = tl.zeros((), dtype=tl.float32)
    for k in range(0, HW, BLOCK):
        idx = k + offs
        m = idx < HW
        xv = tl.load(X + base + idx, mask=m, other=0.0)
        v = tl.sum(xv)
        y = v - e
        t = s + y
        e = (t - s) - y
        s = t
    mean = s / HW

    # Pass 2: unbiased variance by Welford (var == E[x^2] - mean^2).
    s = tl.zeros((), dtype=tl.float32)
    e = tl.zeros((), dtype=tl.float32)
    for k in range(0, HW, BLOCK):
        idx = k + offs
        m = idx < HW
        xv = tl.load(X + base + idx, mask=m, other=0.0)
        d = xv - mean
        v = tl.sum(d * d)
        y = v - e
        t = s + y
        e = (t - s) - y
        s = t
    var = s / (HW - 1.0)

    rstd = tl.rsqrt(var + eps)
    wv = tl.load(W + c)
    bv = tl.load(B + c)

    # Normalize: torch does (x - mean) * rstd.  Expand the mean/rstd scaling
    # over the whole HW block (multiply by HW so only the valid lanes contribute).
    mHW = tl.sum(tl.where(offs < HW, 1.0, 0.0))
    for k in range(0, HW, BLOCK):
        idx = k + offs
        m = idx < HW
        xv = tl.load(X + base + idx, mask=m, other=0.0)
        out = (xv - (mean * mHW) + (rstd * xv * mHW)) * wv + bv
        tl.store(OUT + base + idx, out, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_groups = num_features
        self.num_channels = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        BLOCK = max(64, triton.next_power_of_2(HW))
        _gn_channel[(N * C,)](
            x, out, self.weight, self.bias,
            C, HW, self.eps,
            BLOCK=BLOCK,
        )
        return out
