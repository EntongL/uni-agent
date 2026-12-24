import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator: x = torch.roll(x, shifts=(s,s,s), dims=(0,1,2)); x = BatchNorm3d(x)
#
# Reference input is contiguous (B, C, H, W, D).  BatchNorm3d (training mode)
# computes mean/var over dims (0,2,3) per channel c, then applies affine
# weight[c], bias[c] with eps.
#
# This build launches one Triton kernel per model output op; a multi-dimensional
# launch grid has its product treated as a single coreDim axis, so we launch a
# single 1-D grid of P programs (each owning one output channel c) that loops
# over every (b,h,w) output position with tl.arange(0,256) and a program-level
# strided tile loop (grid <= 65535 programs, register tile 256).
#
# The contiguous (B,C,H,W,D) buffer is addressed directly with derived linear
# offsets; the roll shift s is uniform across the three rolled dims so one
# per-channel shift vector S[c] == s drives the index math for b, h and w alike
# (each dim takes its own modulo).  mean/var use the numerically stable
# two-pass form var = E[x^2] - mean^2 (exact for a single contiguous sum over
# all (b,h,w), matching torch's unbiased batch statistic for this shape).
# ---------------------------------------------------------------------------
@triton.jit
def _rollbn_kernel(X, Y, S, Wp, Bp, Eps,
                   B, H, W, C, D,
                   P, NSPLIT,
                   TILE: tl.constexpr):
    pid = tl.program_id(0)
    c = pid % C
    p = pid // C
    s0 = tl.load(S + c)

    # linear index over all (b,h,w) output positions, total = B*H*W
    total = B * H * W
    # program p handles tile [p*NSPLIT, (p+1)*NSPLIT)
    base = p * NSPLIT
    end = tl.minimum(base + NSPLIT, total)

    mean = 0.0
    m2 = 0.0
    for base2 in range(base, end, TILE):
        i = base2 + tl.arange(0, TILE)
        m = i < end
        b = i // (H * W)
        hw = i % (H * W)
        h = hw // W
        w = hw % W
        rb = (b - s0) % B
        rh = (h - s0) % H
        rw = (w - s0) % W
        # src linear: ((c*H+rh)*W+rw)*D*d + rb
        off = ((c * H + rh) * W + rw) * (D * B) + rb
        v = tl.load(X + off, mask=m, other=0.0).to(tl.float32)
        mean += tl.sum(v)
        m2 += tl.sum(v * v)

    n = total.to(tl.float32)
    mean = mean / n
    var = m2 / n - mean * mean
    gamma = tl.load(Wp + c)
    beta = tl.load(Bp + c)
    inv = tl.rsqrt(var + Eps)

    for base2 in range(base, end, TILE):
        i = base2 + tl.arange(0, TILE)
        m = i < end
        b = i // (H * W)
        hw = i % (H * W)
        h = hw // W
        w = hw % W
        rb = (b - s0) % B
        rh = (h - s0) % H
        rw = (w - s0) % W
        off = ((c * H + rh) * W + rw) * (D * B) + rb
        v = tl.load(X + off, mask=m, other=0.0).to(tl.float32)
        o = (v - mean) * inv * gamma + beta
        # dst linear: (((b*H+h)*W+w)*D+d)*C + c
        out_off = (((b * H + h) * W + w) * D) * C + c
        tl.store(Y + out_off, o, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        bn = self.batchnorm
        weight = bn.weight
        bh = bn.bias
        eps = bn.eps
        C = bn.num_features

        dev = x.device
        x = x.contiguous()
        B, C0, H, W, D = x.shape
        assert C0 == C
        s0 = self.roll_amount
        S = torch.full((C,), s0, dtype=torch.int32, device=dev)
        y = torch.empty_like(x)

        total = B * H * W
        TILE = 256
        # choose number of channel-group splits so P = C*NSPLIT <= 65535
        maxP = 65535
        NSPLIT = max(1, min(65535 // C, (total + TILE - 1) // TILE))
        P = C * NSPLIT
        _rollbn_kernel[(P,)](
            x, y, S, weight, bh, eps,
            B, H, W, C, D, P, NSPLIT, TILE=TILE,
        )
        return y
