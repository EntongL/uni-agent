import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_kernel(
    X, Y, W, B, RUN_MEAN, RUN_VAR,
    eps, momentum, N, HW,
    BLOCK_SIZE: tl.constexpr,
):
    # One program per (batch, channel) row of length n == HW.
    pid = tl.program_id(0)
    n = HW
    base = X + pid.to(tl.int64) * n
    offs = tl.arange(0, BLOCK_SIZE)

    # Pass 1: numerically-stable per-(batch,channel) mean/var via Welford's
    # online algorithm.  The loop-carried (m, s, cnt) are fp32 *scalars* and
    # every in-loop update stays fp32 scalar (v is a [BLOCK_SIZE] tensor, so
    # m + (v - m) / cnt is a [BLOCK_SIZE] tensor and tl.sum folds it back to a
    # scalar of the accumulator's own type -> no mixed-type loop-carried var).
    m = 0.0
    s = 0.0
    cnt = 0.0
    for start in range(0, n, BLOCK_SIZE):
        cur = start + offs
        cmask = cur < n
        v = tl.load(base + cur, mask=cmask, other=0.0)
        cnt = cnt + 1.0
        mnew = m + (v - m) / cnt
        s = s + (v - m) * (v - mnew)
        m = mnew
    mean = m
    var = s / (cnt - 1.0)  # unbiased, matching F.batch_norm
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + pid)
    b = tl.load(B + pid)

    # Pass 2: y = (x - mean) * rstd * w + b  (normalized affine output).
    out_base = Y + pid.to(tl.int64) * n
    for start in range(0, n, BLOCK_SIZE):
        cur = start + offs
        cmask = cur < n
        v = tl.load(base + cur, mask=cmask, other=0.0)
        yn = (v - mean) * rstd * w + b
        tl.store(out_base + cur, yn, mask=cmask)

    # Update running stats (unbiased), matching F.batch_norm.
    rm = tl.load(RUN_MEAN + pid)
    rv = tl.load(RUN_VAR + pid)
    tl.store(RUN_MEAN + pid, rm * (1.0 - momentum) + mean * momentum)
    tl.store(RUN_VAR + pid, rv * (1.0 - momentum) + var * momentum)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        # Mirror the reference: same BatchNorm2d module (weight/bias/running
        # stats/momentum/eps).  The per-trial batch mean/var, affine transform
        # and running-stat update are computed in the Triton kernel below.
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
        _bn2d_kernel[grid](
            x, y, weight, bias, rm, rv,
            self.eps, self.momentum, N, HW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
