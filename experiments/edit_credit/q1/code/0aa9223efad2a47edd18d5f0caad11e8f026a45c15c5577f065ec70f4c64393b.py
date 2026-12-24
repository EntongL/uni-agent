import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_addcmul_kernel(
    X, Y, W, B, RUN_MEAN, RUN_VAR,
    eps, momentum, N, HW,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)  # one program per (batch, channel) pair
    n = HW
    base = X + pid.to(tl.int64) * n
    offs = tl.arange(0, BLOCK_SIZE)

    # Pass 1: per-(batch,channel) mean/var.
    # Accumulate a plain fp64 sum and sum-of-squares; each tile's partial is
    # reduced with tl.sum so the loop-carried accumulators stay fp32 scalars
    # (reassigned to fp32 scalars every iteration, avoiding the mixed-type
    # loop-carried-variable error) and the math is still done in fp64.
    acc = 0.0
    acc2 = 0.0
    for start in range(0, n, BLOCK_SIZE):
        cur = start + offs
        cmask = cur < n
        v = tl.load(base + cur, mask=cmask, other=0.0).to(tl.float64)
        acc += tl.sum(v)
        acc2 += tl.sum(v * v)
    S = acc.to(tl.float64)
    S2 = acc2.to(tl.float64)
    mean = S / n
    var = (S2 - S * S / n) / (n - 1.0)  # unbiased, matching F.batch_norm
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + pid).to(tl.float64)
    b = tl.load(B + pid).to(tl.float64)

    # Pass 2: normalize, affine, then out = y + y*y.
    out_base = Y + pid.to(tl.int64) * n
    for start in range(0, n, BLOCK_SIZE):
        cur = start + offs
        cmask = cur < n
        v = tl.load(base + cur, mask=cmask, other=0.0).to(tl.float64)
        yn = (v - mean) * rstd * w + b
        y = yn + yn * yn
        tl.store(out_base + cur, y, mask=cmask)

    # Update running stats (unbiased), matching F.batch_norm.
    rm = tl.load(RUN_MEAN + pid).to(tl.float64)
    rv = tl.load(RUN_VAR + pid).to(tl.float64)
    tl.store(RUN_MEAN + pid, rm * (1.0 - momentum) + mean * momentum)
    tl.store(RUN_VAR + pid, rv * (1.0 - momentum) + var * momentum)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bn = self.batch_norm
        N, C, H, W = x.shape
        HW = H * W
        y = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        weight = bn.weight if self.affine else torch.ones(C, device=x.device)
        bias = bn.bias if self.affine else torch.zeros(C, device=x.device)
        rm = bn.running_mean if self.track_running_stats else torch.zeros(C, device=x.device)
        rv = bn.running_var if self.track_running_stats else torch.ones(C, device=x.device)

        BLOCK_SIZE = 1024
        grid = (N * C,)
        _bn2d_addcmul_kernel[grid](
            x, y, weight, bias, rm, rv,
            self.eps, self.momentum, N, HW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
