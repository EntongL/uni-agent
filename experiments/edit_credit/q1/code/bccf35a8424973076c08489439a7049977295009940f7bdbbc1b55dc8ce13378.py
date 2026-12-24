import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator: x = torch.roll(x, shifts=(s,s,s), dims=(0,1,2)); x = BatchNorm3d(x)
#
# Reference input layout is contiguous (B, C, H, W, D) with C == D == 32.
# BatchNorm3d (training mode) computes mean/var over dims (0,2,3) per channel c
# (all b,h,w combos), then applies affine weight[c], bias[c] with eps.
#
# The contiguous buffer is addressed with a derived (b,h,w,d,c) -> linear map
# (no reshape/permute copy):
#     lin(b,h,w,d,c) = ((b*H + h)*W + w)*D*D*C + d*D*C + c
# The roll shift s is uniform across the three rolled dims, so one per-channel
# shift vector S[c] == s drives the index math for b, h and w alike (each dim
# takes its own modulo).  Statistics are computed in pass 1 (each program owns
# one c, loops over spatial positions) and applied in pass 2 (each program owns
# one (b,h,c), loops over the (w,d) extent).  Block sizes stay power-of-two and
# <= 32 so the on-device register/coreDim footprint stays within the launch cap.
# ---------------------------------------------------------------------------
@triton.jit
def _bn_stats_kernel(X, S, M, V,
                     B, H, W, D, C,
                     BLOCK_SIZE: tl.constexpr):
    c = tl.program_id(0)
    s0 = tl.load(S + c)
    total = B * H * W * D

    s1 = 0.0
    s2 = 0.0
    for base in range(0, total, BLOCK_SIZE):
        idx = base + tl.arange(0, BLOCK_SIZE)
        b = idx // (H * W * D)
        rem = idx % (H * W * D)
        h = rem // (W * D)
        rem2 = rem % (W * D)
        w = rem2 // D
        d = rem2 % D
        rb = (b - s0) % B
        rh = (h - s0) % H
        rw = (w - s0) % W
        off = ((rb * H + rh) * W + rw) * (D * D * C) + d * (D * C) + c
        val = tl.load(X + off).to(tl.float32)
        s1 += tl.sum(val)
        s2 += tl.sum(val * val)

    n = total.to(tl.float32)
    mean = s1 / n
    var = s2 / n - mean * mean
    tl.store(M + c, mean)
    tl.store(V + c, var)


@triton.jit
def _bn_apply_kernel(X, Y, Wp, Bp, M, V, S, Eps,
                     B, H, W, D, C,
                     BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    c = tl.program_id(2)
    s0 = tl.load(S + c)

    mean = tl.load(M + c)
    var = tl.load(V + c)
    gamma = tl.load(Wp + c)
    beta = tl.load(Bp + c)
    inv = tl.rsqrt(var + Eps)

    rb = (b - s0) % B
    rh = (h - s0) % H
    base_out = ((b * H + h) * W) * (D * D * C)
    base_in = ((rb * H + rh) * W) * (D * D * C)

    WD = W * D
    for base in range(0, WD, BLOCK_SIZE):
        idx = base + tl.arange(0, BLOCK_SIZE)
        w = idx // D
        d = idx % D
        rw = (w - s0) % W
        off_in = base_in + w * (D * D * C) + d * (D * C) + c
        off_out = base_out + w * (D * D * C) + d * (D * C) + c
        val = tl.load(X + off_in).to(tl.float32)
        out = (val - mean) * inv * gamma + beta
        tl.store(Y + off_out, out)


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
        S = torch.full((C,), s0, dtype=torch.int32, device=dev)

        M = torch.empty((C,), dtype=torch.float32, device=dev)
        V = torch.empty((C,), dtype=torch.float32, device=dev)
        y = torch.empty_like(x)

        _bn_stats_kernel[(C,)](
            x, S, M, V, B, H, W, D, C, BLOCK_SIZE=32,
        )

        _bn_apply_kernel[(B, H, C)](
            x, y, weight, bias, M, V, S, eps,
            B, H, W, D, C, BLOCK_SIZE=32,
        )
        return y
