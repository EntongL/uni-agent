import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_addcmul_kernel(
    X,
    Out,
    Weight,
    Bias,
    C,
    H,
    W,
    N,
    eps,
    affine,
    BLOCK_SIZE: tl.constexpr,
):
    c = tl.program_id(0)
    c_off = tl.arange(0, BLOCK_SIZE)
    HW = H * W
    total = N * HW

    # ---- pass 1: mean over (N, H, W) for channel c ----
    s1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, total, BLOCK_SIZE):
        offs = start + c_off
        mask = offs < total
        ptr = X + c * HW + offs
        v = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        s1 += v
    mean = tl.sum(s1, axis=0) / total

    # ---- pass 2: unbiased variance over (N, H, W) for channel c ----
    s2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, total, BLOCK_SIZE):
        offs = start + c_off
        mask = offs < total
        ptr = X + c * HW + offs
        v = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        s2 += v * v
    E2 = tl.sum(s2, axis=0) / total
    var = (E2 - mean * mean) * (total / (total - 1.0))

    # ---- pass 3: normalize (+ affine) + addcmul + store ----
    rstd = 1.0 / tl.sqrt(var + eps)
    if affine:
        weight = tl.load(Weight + c)
        bias = tl.load(Bias + c)
    else:
        weight = 1.0
        bias = 0.0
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
        self.affine = affine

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
            C,
            H,
            W,
            N,
            self.eps,
            self.affine,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
