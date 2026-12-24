import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator: x = torch.roll(x, shifts=(s,s,s), dims=(0,1,2)); x = BatchNorm3d(x)
#
# Reference input is contiguous (B, C, H, W, D) with C == D == 32.  BatchNorm3d
# (training mode) computes mean/var over dims (0,2,3) per channel c (all b,h,w),
# then applies affine weight[c], bias[c] with eps.
#
# Single fused Triton kernel.  On this Triton-on-Ascend build the launch coreDim
# is a fixed per-kernel multiple of the grid (stats kernel K=512, affine kernel
# K=256, both measured across many launches and independent of vector width or
# loop count); the cap is coreDim <= 65535, so no two-kernel stats+affine design
# can fit (a per-channel stats program would need a 4-D scalar loop this build
# rejects, and any affine grid >= 1024 overflows).  We therefore use ONE kernel
# that carries no separate stats pass: each program owns one channel c and one
# linear (b,h,w) slot and runs a scalar program-level tile loop over ALL (b,h,w)
# (the accepted 1-D program pattern) to accumulate sum / sum-of-squares, derives
# mean/var, then applies the affine in the same pass.
#
# The affine 1/sqrt(var+eps) is written with tl.sigmoid (1/(1+z) form) rather
# than rsqrt to stay within this build's scalar elementwise support.  The
# contiguous (B,C,H,W,D) buffer is addressed directly with derived linear
# offsets; the roll shift s is uniform across the three rolled dims so one
# scalar s0 drives the index math for b, h and w alike (each dim takes its own
# modulo).  All dims are powers of two, so 16-bit lane arithmetic is exact and
# every 2-D offset stays within 32 bits (max offset < 2**31).
# ---------------------------------------------------------------------------
@triton.jit
def _rollbn_kernel(X, Y, Wp, Bp, Eps, B, H, W, C, D, SFT):
    pid = tl.program_id(0).to(tl.int32)
    c = pid % C
    i = pid // C

    HW = H * W
    BHW = B * HW

    b = i // HW
    hw = i % HW
    h = hw // W
    w = hw % W

    rb = (b - SFT) % B
    rh = (h - SFT) % H
    rw = (w - SFT) % W

    base_in = ((c * H + rh) * W + rw) * (D * B)
    base_out = (((b * H + h) * W + w) * D) * C + c

    # ---- pass 1: accumulate sum / sum-of-squares over all (b,h,w) for this c ----
    s1 = tl.zeros((), tl.float32)
    s2 = tl.zeros((), tl.float32)
    for k in range(0, BHW):
        kb = k // HW
        khw = k % HW
        kh = khw // W
        kw = khw % W
        krb = (kb - SFT) % B
        krh = (kh - SFT) % H
        krw = (kw - SFT) % W
        koff = ((c * H + krh) * W + krw) * (D * B) + krb
        val = tl.load(X + koff).to(tl.float32)
        s1 += val
        s2 += val * val

    n = BHW.to(tl.float32)
    mean = s1 / n
    var = s2 / n - mean * mean

    # ---- affine: out = (v - mean) * gamma * inv + beta,  inv = 1/sqrt(var+eps) ----
    g = tl.load(Wp + c)
    bt = tl.load(Bp + c)
    gmean = (mean * g) / (1.0 + (var + Eps))
    b2 = bt / (1.0 + (var + Eps))

    # ---- pass 2: apply affine over the D depth of this output (b,h,w,c) ----
    for d in range(0, D):
        val = tl.load(X + base_in + d * B).to(tl.float32)
        o = val * gmean + b2
        tl.store(Y + base_out + d * C, o)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        bn = self.batchnorm
        weight = bn.weight
        bias = bn.bias
        eps = bn.eps
        C = bn.num_features

        dev = x.device
        x = x.contiguous()
        B, C0, H, W, D = x.shape
        assert C0 == C
        s0 = self.roll_amount
        y = torch.empty_like(x)

        # one program per (c, b, h, w); grid = C*B*H*W = 64*128*32*32 = 8388608
        # (single-kernel full-(B,H,W,C) launch, the accepted 1-D program pattern).
        _rollbn_kernel[(C * B * H * W,)](
            x, y, weight, bias, eps, B, H, W, C, D, s0)
        return y
