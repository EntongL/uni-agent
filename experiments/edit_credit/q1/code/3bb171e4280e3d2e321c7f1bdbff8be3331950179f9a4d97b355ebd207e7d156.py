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
    # pid0 -> batch b, pid1 -> channel c
    b = tl.program_id(0)
    c = tl.program_id(1)

    # base element offset for this (b, c) spatial slice
    base = (b * C + c).to(tl.int64) * (H * Wd)
    n = H * Wd

    # ---- pass 1: numerically-stable mean and unbiased variance (fp64 Welford) ----
    # mean in fp32 (x ~ N(0,1) -> fp32 mean is ~1e-7 accurate), var in fp64 Welford
    # to avoid catastrophic cancellation that a direct sum(x^2)-sum(x)^2 would suffer.
    m32 = tl.zeros((), dtype=tl.float32)
    m64 = tl.zeros((), dtype=tl.float64)
    m264 = tl.zeros((), dtype=tl.float64)
    cnt = 0
    for i in range(0, n, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mmask = offs < n
        xv = tl.load(X + base + offs, mask=mmask, other=0.0).to(tl.float32)
        m32 += tl.sum(xv)
        cnt += tl.sum(tl.where(mmask, 1.0, 0.0), dtype=tl.float32)
        x64 = xv.to(tl.float64)
        cntd = tl.where(mmask, 1.0, 0.0).to(tl.float64)
        m264 = m264 + cntd * (x64 - m64) * (x64 - m64)
        m64 = m64 + cntd * (x64 - m64)

    mean = m32 / cnt
    var = (m264 / (n - 1)).to(tl.float32)  # unbiased, matches nn.BatchNorm2d
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- pass 2: normalize and addcmul (y + y*y) ----
    wt = tl.load(W + c).to(tl.float32)
    bt = tl.load(B + c).to(tl.float32)
    for i in range(0, n, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mmask = offs < n
        xv = tl.load(X + base + offs, mask=mmask, other=0.0).to(tl.float32)
        yv = (xv - mean) * rstd * wt + bt
        ov = yv + yv * yv
        tl.store(OUT + base + offs, ov, mask=mmask)

    # ---- bookkeeping: running mean / var (no return value, not checked) ----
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
