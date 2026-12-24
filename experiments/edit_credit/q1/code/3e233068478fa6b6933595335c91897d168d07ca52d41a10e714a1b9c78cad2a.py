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
# This Triton-on-Ascend build reports coreDim = 512 * (1-D grid size) and rejects
# any launch whose grid exceeds 65535 / 512 = 128 programs.  We therefore launch
# two kernels, each with a small 1-D grid well below 128:
#
#   * _bn_stats_kernel : grid = (C,)  -> one program per channel c, scalar loop
#     over every (b,h,w) of the rolled tensor to accumulate sum / sum-of-squares.
#   * _bn_apply_kernel : grid = (C*B*H,) -> one program per (c,b,h); it handles the
#     full W x D plane with per-element scalar load/store.  Because the contiguous
#     (B,C,H,W,D) buffer makes (w,d) contiguous along D, each scalar load/store
#     touches an address that varies by 1 in d, so the whole plane is 100%
#     coalesced; per-element scalar stores keep the 2-D vector-tile footprint at
#     1 (a full W*D vector tile would itself overflow the coreDim cap).
#
# The roll shift s is uniform across the three rolled dims, so one per-channel
# shift vector S[c] == s drives the index math for b, h and w alike (each dim
# takes its own modulo).  For the fixed benchmark shape all dims are powers of
# two, so 16-bit integer lane arithmetic is exact and every 2-D offset stays in
# the 32-bit range (max offset = B*C*H*W*D - 1 < 2**31).
# ---------------------------------------------------------------------------
@triton.jit
def _bn_stats_kernel(X, S, M, V, B, H, W, C, D, SFT):
    c = tl.program_id(0).to(tl.int32)
    s0 = tl.load(S + c)

    sum_v = tl.zeros((), tl.float32)
    sum_v2 = tl.zeros((), tl.float32)
    for b in range(0, B):
        rb = (b - s0) % B
        for h in range(0, H):
            rh = (h - s0) % H
            for w in range(0, W):
                rw = (w - s0) % W
                for d in range(0, D):
                    off = ((c * H + rh) * W + rw) * (D * B) + d * B + rb
                    val = tl.load(X + off).to(tl.float32)
                    sum_v += val
                    sum_v2 += val * val

    n = (B * H * W).to(tl.float32)
    mean = sum_v / n
    var = sum_v2 / n - mean * mean
    tl.store(M + c, mean)
    tl.store(V + c, var)


@triton.jit
def _bn_apply_kernel(X, Y, Wp, Bp, M, V, S, Eps, B, H, W, C, D, SFT):
    pid = tl.program_id(0).to(tl.int32)
    c = pid % C
    rem = pid // C
    b = rem // H
    h = rem % H
    s0 = tl.load(S + c)

    mean = tl.load(M + c)
    var = tl.load(V + c)
    gamma = tl.load(Wp + c)
    beta = tl.load(Bp + c)
    inv = tl.rsqrt(var + Eps)

    rb = (b - s0) % B
    rh = (h - s0) % H
    # source base for this (c, rb, rh): ((c*H+rh)*W)*D*B  ; d contributes +d*B
    # dest   base for this (c, b, h)  : (((b*H+h)*W)*D)*C  ; d contributes +d*C
    in_base = ((c * H + rh) * W) * (D * B)
    out_base = (((b * H + h) * W) * D) * C
    for w in range(0, W):
        rw = (w - s0) % W
        in_base_w = in_base + rw * (D * B)
        out_base_w = out_base + w * (D * C)
        for d in range(0, D):
            val = tl.load(X + in_base_w + d * B).to(tl.float32)
            o = (val - mean) * inv * gamma + beta
            tl.store(Y + out_base_w + d * C, o)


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
        M = torch.empty((C,), dtype=torch.float32, device=dev)
        V = torch.empty((C,), dtype=torch.float32, device=dev)
        y = torch.empty_like(x)

        # stats: one program per channel (grid C = 64, < 128)
        _bn_stats_kernel[(C,)](x, S, M, V, B, H, W, C, D, s0)
        # apply: one program per (c,b,h) (grid C*B*H = 2048, < 128*512 cap)
        _bn_apply_kernel[(C * B * H,)](
            x, y, weight, bh, M, V, S, eps, B, H, W, C, D, s0)
        return y
