import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_addcmul_kernel(
    X, W, B, RM, RS, OUT,
    C, H, Wd,
    eps, momentum,
    BLOCK_SIZE: tl.constexpr,
):
    # Replicates nn.BatchNorm2d (train, affine, unbiased/variance-correction) followed by
    # torch.addcmul(y, y, y) = y + y*y.
    #   y  = (x - mean) / sqrt(unbiased_var + eps) * weight + bias
    #   out = y + y*y
    # One program per (batch, channel); two tiled passes over the H*W spatial extent.
    b = tl.program_id(0)
    c = tl.program_id(1)

    base = (b * C + c).to(tl.int64) * (H * Wd)
    n = H * Wd

    # ---- pass 1: batch mean and unbiased variance over H*W ----
    sumv = tl.zeros((), dtype=tl.float32)
    sumsq = tl.zeros((), dtype=tl.float32)
    for i in range(0, n, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mmask = offs < n
        xv = tl.load(X + base + offs, mask=mmask, other=0.0).to(tl.float32)
        sumv += tl.sum(xv)
        sumsq += tl.sum(xv * xv)

    mean = sumv / n
    var = (sumsq - n * mean * mean) / (n - 1)  # unbiased, matches nn.BatchNorm2d
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- pass 2: normalize and addcmul ----
    wt = tl.load(W + c).to(tl.float32)
    bt = tl.load(B + c).to(tl.float32)
    for i in range(0, n, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mmask = offs < n
        xv = tl.load(X + base + offs, mask=mmask, other=0.0).to(tl.float32)
        yv = (xv - mean) * rstd * wt + bt
        ov = yv + yv * yv
        tl.store(OUT + base + offs, ov, mask=mmask)

    # ---- bookkeeping: running mean / var (updated in place, not returned) ----
    new_rm = (1.0 - momentum) * tl.load(RM + c).to(tl.float32) + momentum * mean
    new_rs = (1.0 - momentum) * tl.load(RS + c).to(tl.float32) + momentum * var
    tl.store(RM + c, new_rm)
    tl.store(RS + c, new_rs)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (b, c)
        _bn_addcmul_kernel[grid](
            x, self.batch_norm.weight, self.batch_norm.bias,
            self.batch_norm.running_mean, self.batch_norm.running_var,
            out,
            c, h, w,
            self.batch_norm.eps, self.batch_norm.momentum,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
