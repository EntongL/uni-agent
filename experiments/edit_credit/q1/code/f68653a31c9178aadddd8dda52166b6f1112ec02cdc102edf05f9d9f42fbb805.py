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
    # num_groups == num_channels, so every group is exactly one channel and the
    # per-(n, channel) reduction runs over that channel's HW spatial elements.
    # Grid is (N * C).
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C
    base = (n * C + c) * HW

    offs = tl.arange(0, BLOCK)
    mask = offs < HW

    # Pass 1: mean (double-precision accumulation keeps the 2^20..2^23 element
    # partial sums stable in fp32, mirroring torch's fp64 reduction).
    s = tl.zeros((), dtype=tl.float64)
    for k in tl.range(0, HW, BLOCK):
        idx = k + offs
        m = idx < HW
        xv = tl.load(X + base + idx, mask=m, other=0.0).to(tl.float64)
        s += tl.sum(xv)
    mean = s / HW

    # Pass 2: unbiased variance by Welford (var == E[x^2] - mean^2, no
    # catastrophic cancellation for near-unit-variance data).
    s = tl.zeros((), dtype=tl.float64)
    for k in tl.range(0, HW, BLOCK):
        idx = k + offs
        m = idx < HW
        xv = tl.load(X + base + idx, mask=m, other=0.0).to(tl.float64)
        d = xv - mean
        s += tl.sum(d * d)
    var = s / (HW - 1.0)

    rstd = tl.rsqrt(var + eps).to(tl.float32)
    wv = tl.load(W + c).to(tl.float32)
    bv = tl.load(B + c).to(tl.float32)

    # Normalize: torch does (x - mean) * rstd; expand the mean/rstd scaling over
    # the whole HW block (multiply by HW so only masked lanes contribute).
    mHW = tl.sum(tl.where(mask, 1.0, 0.0))
    for k in tl.range(0, HW, BLOCK):
        idx = k + offs
        m = idx < HW
        xv = tl.load(X + base + idx, mask=m, other=0.0).to(tl.float32)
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
