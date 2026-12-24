import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator:  out = BatchNorm3d( roll(x, shifts=(s,s,s), dims=(0,1,2)) )
#
# torch.roll(x, shifts=(s0,s1,s2), dims=(0,1,2)) is a periodic gather:
#     y[b,f,h,w,d] = x[(b-s0)%B, (f-s1)%F, (h-s1)%H, (w-s1)%W, (d-s1)%D]
# with a data-dependent (non-affine) index map, so it is materialised in
# Triton as a real gather.  BatchNorm3d is then applied with affine gamma/beta
# (running stats are frozen in eval and kept frozen even in train).  Statistics
# are reduced per-channel over (B,H,W,D) in fp32; normalize/scale stays in the
# tensor dtype.
#
# Layout: x is [B,F,H,W,D] contiguous; for fixed channel f the spatial index
# u = b*(H*W*D) + h*(W*D) + w*D + d maps to a flat element offset f*(B*H*W*D)
# + u  (contiguous within a channel).  The gather source (data-dependent) is
# read at one element per scalar loop iteration, while the affine store is a
# single bounded 1024-tile per channel program, so per-program live memory and
# instruction footprint stay small (AICore-safe).  Each channel's elements are
# visited in ascending flat order (matches torch fp32 accumulate).
# ---------------------------------------------------------------------------


@triton.jit
def _roll_reduce_kernel(
    X,
    SUM, SQSUM,
    B, F, H, W, D,
    s0, s1, s2,
    BHWD,
    BT: tl.constexpr,
):
    f = tl.program_id(0)
    sfd = f * (B * H * W * D)
    offs = tl.arange(0, BT)
    dst = sfd + offs
    acc_s = tl.zeros((BT,), tl.float32)
    acc_q = tl.zeros((BT,), tl.float32)
    for t in range(0, BHWD, BT):
        t0 = t + offs
        d = t0 % D
        t1 = t0 // D
        w = t1 % W
        t2 = t1 // W
        h = t2 % H
        b = t2 // H
        src = ((b - s0) % B) * (F * H * W * D) + \
              ((f - s1) % F) * (H * W * D) + \
              ((h - s1) % H) * (W * D) + \
              ((w - s1) % W) * D + \
              ((d - s1) % D)
        x = tl.load(X + src).to(tl.float32)
        acc_s += x
        acc_q += x * x
    tl.store(SUM + dst, acc_s)
    tl.store(SQSUM + dst, acc_q)


@triton.jit
def _bn_apply_kernel(
    X, Y, GAMMA, BETA, MEAN, RSQ,
    B, F, H, W, D,
    s0, s1, s2,
    BHWD,
    BT: tl.constexpr,
):
    f = tl.program_id(0)
    sfd = f * (B * H * W * D)
    offs = tl.arange(0, BT)
    dst = sfd + offs
    for t in range(0, BHWD, BT):
        t0 = t + offs
        d = t0 % D
        t1 = t0 // D
        w = t1 % W
        t2 = t1 // W
        h = t2 % H
        b = t2 // H
        src = ((b - s0) % B) * (F * H * W * D) + \
              ((f - s1) % F) * (H * W * D) + \
              ((h - s1) % H) * (W * D) + \
              ((w - s1) % W) * D + \
              ((d - s1) % D)
        x = tl.load(X + src)
        xf = x.to(tl.float32)
        m = tl.load(MEAN + f)
        rsq = tl.load(RSQ + f)
        gmul = tl.load(GAMMA + f)
        badd = tl.load(BETA + f)
        y = (xf - m) * (gmul * rsq) + badd
        y = y.to(x.dtype)
        tl.store(Y + dst, y)


def _largest_pow2_divisor(n):
    d = 1
    while n % (d * 2) == 0:
        d *= 2
    return d


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = int(shift_amount)
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        if not x.is_contiguous():
            x = x.contiguous()
        bn = self.batchnorm
        B, F, H, W, D = x.shape
        s = self.roll_amount
        s0 = s % B
        s1 = s % F
        s2 = s % H  # == s % W == s % D since H == W == D

        BHWD = H * W * D
        BT = _largest_pow2_divisor(BHWD)
        while BT > 1024:
            BT //= 2
        if BT < 32:
            BT = 1

        N = float(B * H * W * D)
        mean = torch.empty((F,), device=x.device, dtype=torch.float32)
        rsq = torch.empty((F,), device=x.device, dtype=torch.float32)

        sum_all = torch.empty((F, BHWD), device=x.device, dtype=torch.float32)
        sqsum_all = torch.empty((F, BHWD), device=x.device, dtype=torch.float32)
        _roll_reduce_kernel[(F,)](
            x, sum_all, sqsum_all,
            B, F, H, W, D, s0, s1, s2,
            BHWD,
            BT=BT,
        )
        for f in range(F):
            s = s_sum = sum_all[f]
            q = q_sum = sqsum_all[f]
            mean[f] = torch.sum(s) / N
            var = torch.sum(q) / N - mean[f] * mean[f]
            rsq[f] = torch.sqrt(var.clamp(min=1e-12))

        gamma = bn.weight
        beta = bn.bias
        if not gamma.is_contiguous():
            gamma = gamma.contiguous()
        if not beta.is_contiguous():
            beta = beta.contiguous()

        out = torch.empty_like(x)
        _bn_apply_kernel[(F,)](
            x, out, gamma, beta, mean, rsq,
            B, F, H, W, D, s0, s1, s2,
            BHWD,
            BT=BT,
        )
        return out
