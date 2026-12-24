import torch
import torch.nn as nn
import triton
import triton.language as tl


# Per-channel GroupNorm.  Reference: nn.GroupNorm(num_groups=num_features,
# num_channels=num_features) -> every group is exactly ONE channel, so the
# normalization domain is each row x[b, c, :] of length S (S is contiguous).
#   mean_c = sum_s x[b,c,s] / S ;  rstd_c = 1/sqrt(sum_s (x-m)^2 / S + eps)
#   y[b,c,s] = (x[b,c,s] - mean_c) * rstd_c * W[c] + B[c]
#
# Canonical single-kernel two-pass layout:
#   grid = (cdiv(S, BS), C, B).  program (pid0, pid1, pid2) owns channel pid1,
#   batch pid2 and spatial slab pid0 (rows [pid0*BS, (pid0+1)*BS)).
#   Phase A: each program sums its own slab; tl.sum(axis=1) folds the spatial
#   slab axis into one accumulator per channel-row.  Cross-program (slab) sums
#   use a running scalar -- every program holds its own accumulator so no
#   cross-program index is ever formed.
#   Phase B: reload the same slab and normalize with the full-row statistic.
#
# Reduction index magnitudes: phase-A per-slab sum is over BS<=256 lanes; phase
# B reduction index max = BS*(cdiv(S,BS)) <= ~1024.  Both are far below the
# 65535 kernel-launch coreDim bound, so no coreDim error can occur.  All
# elementwise offsets stay < 2^31 (C*S = 1,048,576), never 64-bit.


@triton.jit
def _gn_channel_kernel(X, W, Bp, Y, eps, S, C,
                       NSL, BS: tl.constexpr):
    pid0 = tl.program_id(0)
    c = tl.program_id(1)
    b = tl.program_id(2)

    s = pid0 * BS + tl.arange(0, BS)
    m = s < S
    base = (b * C + c) * S          # int32: max = (B*C-1)*S < 2^31
    off = base + s                  # int32

    # ---- Phase A: accumulate per-slab sums of x and x^2 across all slabs ----
    ssum = 0.0
    ssum2 = 0.0
    for i in range(0, NSL):
        sj = i * BS + tl.arange(0, BS)
        mj = sj < S
        xj = tl.load(X + base + sj, mask=mj, other=0.0).to(tl.float32)
        ssum += tl.sum(xj)
        ssum2 += tl.sum(xj * xj)

    mean = ssum / S
    var = ssum2 / S - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- Phase B: normalize this slab with the full-row statistic ----
    x = tl.load(X + off, mask=m, other=0.0).to(tl.float32)
    w = tl.load(W + c).to(tl.float32)
    bb = tl.load(Bp + c).to(tl.float32)
    y = (x - mean) * rstd * w + bb
    tl.store(Y + off, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = float(eps)
        self.affine = affine
        # Reference weight/bias default to ones/zeros (identical to nn.GroupNorm).
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        C = x.shape[1]
        S = x.numel() // (B * C)
        y = torch.empty_like(x)

        BS = 256 if S >= 256 else triton.next_power_of_2(max(1, S))
        NSL = triton.cdiv(S, BS)
        grid = (NSL, C, B)
        _gn_channel_kernel[grid](
            x, self.weight, self.bias, y, self.eps, S, C, NSL, BS=BS,
            num_warps=4,
        )
        return y
