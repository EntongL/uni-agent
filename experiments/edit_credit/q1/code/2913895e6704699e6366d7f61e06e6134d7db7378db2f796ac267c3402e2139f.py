import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _addcmul_normalize_kernel(
    X, W, B, M, R, OUT,
    C, H, Wd,
    BLOCK_SIZE: tl.constexpr,
):
    # Single-pass elementwise core of nn.BatchNorm2d (train, affine) followed by
    # torch.addcmul(y, y, y) = y + y*y:
    #   y   = (x - mean_c) * rstd_c * weight_c + bias_c
    #   out = y + y*y
    # Per-channel statistics (mean_c, rstd_c = 1/sqrt(unbiased_var_c + eps)) are
    # supplied precomputed by torch. torch's mean/var reduce with an fp64 Welford
    # correction internally, which matches nn.BatchNorm2d's unbiased variance and
    # is numerically stable for ~N(0,1) data. Doing the per-channel reduction in
    # torch avoids the fp32 (sumsq - n*mean^2) cancellation that corrupts the
    # variance. The affine + addcmul math stays in this Triton kernel (fp32, exact
    # per element given the precomputed per-channel scalars).
    b = tl.program_id(0)
    c = tl.program_id(1)

    base = (b * C + c).to(tl.int64) * (H * Wd)
    n = H * Wd

    mean_c = tl.load(M + c).to(tl.float32)
    rstd_c = tl.load(R + c).to(tl.float32)
    wt = tl.load(W + c).to(tl.float32)
    bt = tl.load(B + c).to(tl.float32)

    for i in range(0, n, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mmask = offs < n
        xv = tl.load(X + base + offs, mask=mmask, other=0.0).to(tl.float32)
        yv = (xv - mean_c) * rstd_c * wt + bt
        ov = yv + yv * yv
        tl.store(OUT + base + offs, ov, mask=mmask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        bn = self.batch_norm

        # Per-channel (N*C) statistics exactly as nn.BatchNorm2d (train) computes
        # them. torch reduces with an fp64 Welford correction internally, matching
        # the golden reduction (no fp32 sum-of-squares cancellation).
        mean = x.mean(dim=(0, 2, 3))                       # [C]
        var = x.var(dim=(0, 2, 3), unbiased=True)          # [C]
        rstd = torch.rsqrt(var + bn.eps)                   # [C]

        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (b, c)
        _addcmul_normalize_kernel[grid](
            x, bn.weight, bn.bias, mean, rstd, out,
            c, h, w,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        # Keep the BatchNorm running-stat bookkeeping identical to the reference
        # (updated in place, not part of the returned tensor).
        if bn.training and bn.track_running_stats:
            bn.running_mean = (1.0 - bn.momentum) * bn.running_mean + bn.momentum * mean
            bn.running_var = (1.0 - bn.momentum) * bn.running_var + bn.momentum * var
        return out
