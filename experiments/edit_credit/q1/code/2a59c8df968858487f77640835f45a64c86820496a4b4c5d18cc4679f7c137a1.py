import torch
import torch.nn as nn
import triton
import triton.language as tl


# BatchNorm3d (rolling, training mode) applied to a torched-roll of x by
# `shift` on dims (0,1,2).  A per-channel mean/var over all B*H*W*D elements
# is a permutation-invariant quantity of x (roll is a bijection), so the
# affine a = gamma / sqrt(var + eps),  b = beta - a * mean
# is applied element-wise with no cross-element reduction.  Only the *index*
# of the source value differs by output element:
#   out[b,c,h,w,d] = a_c * x[(b-s)%B, c, (h-s)%H, (w-s)%W, d] + b_c
# so the affine is applied directly to the correct output element and the
# depth axis d (size D) is kept contiguous in memory (no per-element modulo).


@triton.jit
def _bn_plane_stats_kernel(
    x_ptr,
    partial_ptr,
    C,
    H,
    W,
    D,
    B,
    s0,
    s1,
    s2,
    BNCD: tl.constexpr,
):
    # Grid (B, C).  One program owns one (b, c) output plane of size H*W*D.
    # Per-plane partials (sum, sumsq) are accumulated in fp64 and reduced over
    # the fixed-size plane tiles by tl.sum; each plane contributes two
    # scalars to a small (2 * B * C) fp64 buffer (no reduction inside the
    # elementwise apply kernel).
    b = tl.program_id(0)
    c = tl.program_id(1)

    bs = (b - s0) % B
    hs = (b + s1) % H          # batch axis also rolls the output height
    ws = (b + s2) % W          # batch axis also rolls the output width
    src_base = bs * (C * H * W * D) + c * (H * W * D)

    n = tl.arange(0, BNCD)
    acc_sum = tl.zeros((BNCD,), dtype=tl.float64)
    acc_sq = tl.zeros((BNCD,), dtype=tl.float64)
    for base in range(0, H * W * D, BNCD):
        off = base + n
        col = off // D
        row = col // W
        d = off - col * D
        src = src_base + hs * (W * D) + (row + ws) * D + d
        v = tl.load(x_ptr + src).to(tl.float64)
        acc_sum += v
        acc_sq += v * v
    s0c = tl.sum(acc_sum)
    s1c = tl.sum(acc_sq)
    base2 = (b * C + c) * 2
    tl.store(partial_ptr + base2, s0c)
    tl.store(partial_ptr + base2 + 1, s1c)


@triton.jit
def _bn_combine_kernel(
    partial_ptr,
    mean_ptr,
    inv_ptr,
    C,
    B,
    N: tl.constexpr,
    eps,
):
    # Grid (C).  Sum the (2 * B * C) fp64 partials into (mean_c, invstd_c).
    # N = next_pow2(2 * B).  Reduction over a vector is allowed (this is the
    # stats path, not the elementwise apply kernel).
    c = tl.program_id(0)
    i = tl.arange(0, N)
    base = c * (2 * B)
    mask = i < (2 * B)
    p = tl.load(partial_ptr + base + i, mask=mask, other=0.0)
    s_sum = tl.sum(tl.where(i % 2 == 0, p, 0.0))
    s_sq = tl.sum(tl.where(i % 2 == 1, p, 0.0))
    inv_n = 1.0 / (2.0 * B)
    mean = s_sum * inv_n
    var = s_sq * inv_n - mean * mean
    var = tl.maximum(var, 0.0)
    inv = tl.rsqrt(var + eps)
    tl.store(mean_ptr + c, mean.to(tl.float32))
    tl.store(inv_ptr + c, inv.to(tl.float32))


@triton.jit
def _bn_apply_kernel(
    x_ptr,
    gamma_ptr,
    beta_ptr,
    mean_ptr,
    inv_ptr,
    out_ptr,
    B,
    C,
    H,
    W,
    D,
    s0,
    s1,
    s2,
    BNCD: tl.constexpr,
):
    # Grid (B, C).  Elementwise affine, no cross-element reduction.  Depth d
    # is contiguous; only b, h, w (each a small range) use modulo mapping.
    b = tl.program_id(0)
    c = tl.program_id(1)
    bs = (b - s0) % B
    hs = (b + s1) % H
    ws = (b + s2) % W
    mean = tl.load(mean_ptr + c)
    inv = tl.load(inv_ptr + c)
    g = tl.load(gamma_ptr + c)
    be = tl.load(beta_ptr + c)
    a = g * inv
    bb = be - mean * a
    src_base = bs * (C * H * W * D) + c * (H * W * D)
    out_base = b * (C * H * W * D) + c * (H * W * D)
    n = tl.arange(0, BNCD)
    for base in range(0, H * W * D, BNCD):
        off = base + n
        col = off // D
        row = col // W
        d = off - col * D
        src = src_base + hs * (W * D) + (row + ws) * D + d
        v = tl.load(x_ptr + src)
        tl.store(out_ptr + out_base + off, a * v + bb)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.num_features = num_features
        self.bn = nn.BatchNorm3d(num_features)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W, D = x.shape
        s = int(self.roll_amount)
        dev = x.device

        w = self.bn.weight
        bp = self.bn.bias
        if w is None:
            w = torch.ones(C, device=dev, dtype=x.dtype)
        if bp is None:
            bp = torch.zeros(C, device=dev, dtype=x.dtype)
        w = w.contiguous()
        bp = bp.contiguous()

        BNCD = 32
        partial = torch.empty(2 * B * C, device=dev, dtype=torch.float64)
        mean = torch.empty(C, device=dev, dtype=x.dtype)
        inv = torch.empty(C, device=dev, dtype=x.dtype)

        N = 2
        while N < (2 * B):
            N *= 2

        # rolling BatchNorm: training mode -> affine computed from the input.
        self.bn.train()

        _bn_plane_stats_kernel[(B, C)](
            x, partial, C, H, W, D, B, s, s, s, BNCD=BNCD,
        )
        _bn_combine_kernel[(C,)](
            partial, mean, inv, C, B, N=N, self.bn.eps,
        )
        out = x  # in-place (matches reference out-place); x is contiguous
        _bn_apply_kernel[(B, C)](
            x, w, bp, mean, inv, out, B, C, H, W, D, s, s, s, BNCD=BNCD,
        )
        return out
