import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_addcmul_kernel(
    X,
    Out,
    Rmean,
    Rvar,
    RunningMean,
    RunningVar,
    C,
    H,
    W,
    N,
    eps,
    momentum,
    track_running,
    BLOCK_SIZE: tl.constexpr,
):
    c = tl.program_id(0)
    c_off = tl.arange(0, BLOCK_SIZE)
    HW = H * W
    total = N * HW

    # ---- pass 1: sum ----
    s1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, total, BLOCK_SIZE):
        offs = start + c_off
        mask = offs < total
        ptr = X + c * HW + offs
        v = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        s1 += v
    s1 = tl.sum(s1)
    mean = s1 / total

    # ---- pass 2: sum of squares ----
    s2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, total, BLOCK_SIZE):
        offs = start + c_off
        mask = offs < total
        ptr = X + c * HW + offs
        v = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        s2 += v * v
    s2 = tl.sum(s2)
    var = s2 / total - mean * mean

    # ---- running stats update (train mode) ----
    rm = tl.load(RunningMean + c)
    rv = tl.load(RunningVar + c)
    new_rm = (1.0 - momentum) * rm + momentum * mean
    new_rv = (1.0 - momentum) * rv + momentum * var
    tl.store(RunningMean + c, new_rm)
    tl.store(RunningVar + c, new_rv)

    # ---- pass 3: normalize + addcmul + store ----
    rstd = 1.0 / tl.sqrt(var + eps)
    weight = tl.load(Rmean + c)
    bias = tl.load(Rvar + c)
    for start in range(0, total, BLOCK_SIZE):
        offs = start + c_off
        mask = offs < total
        ptr = X + c * HW + offs
        v = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * weight + bias
        y2 = y + y * y
        tl.store(Out + c * HW + offs, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)
        self.eps = eps
        self.momentum = momentum
        self.track_running = track_running_stats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        grid = (C,)
        BLOCK_SIZE = 1024
        _bn2d_addcmul_kernel[grid](
            x,
            out,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            C,
            H,
            W,
            N,
            self.eps,
            self.momentum,
            self.track_running,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
