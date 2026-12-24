import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_reduce_kernel(X, M, S2, C, HW, total, BLOCK_SIZE: tl.constexpr):
    c = tl.program_id(0)
    HWi = HW
    s1 = 0.0
    s2 = 0.0
    for start in range(0, total, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        v = tl.load(X + c * HWi + offs, mask=mask, other=0.0).to(tl.float32)
        s1 += tl.sum(v, axis=0)
        s2 += tl.sum(v * v, axis=0)
    tl.atomic_add(M + c, s1)
    tl.atomic_add(S2 + c, s2)


@triton.jit
def _bn2d_apply_kernel(X, Out, M, S2, Weight, Bias, C, HW, N, eps, affine, BLOCK_SIZE: tl.constexpr):
    c = tl.program_id(0)
    HWi = HW
    total = N * HWi
    mean = tl.load(M + c) / (C * total)
    E2 = tl.load(S2 + c) / (C * total)
    var = (E2 - mean * mean) * (total / (total - 1.0))
    rstd = 1.0 / tl.sqrt(var + eps)
    if affine:
        weight = tl.load(Weight + c)
        bias = tl.load(Bias + c)
    else:
        weight = 1.0
        bias = 0.0
    for start in range(0, total, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        v = tl.load(X + c * HWi + offs, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * weight + bias
        y2 = y + y * y
        tl.store(Out + c * HWi + offs, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)
        self.eps = eps
        self.affine = affine

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        HW = H * W
        total = N * HW
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        M = torch.zeros(C, device=x.device, dtype=torch.float32)
        S2 = torch.zeros(C, device=x.device, dtype=torch.float32)
        _bn2d_reduce_kernel[(C,)](x, M, S2, C, HW, total, BLOCK_SIZE=BLOCK_SIZE)
        _bn2d_apply_kernel[(C,)](x, out, M, S2, self.batch_norm.weight, self.batch_norm.bias,
                                 C, HW, N, self.eps, self.affine, BLOCK_SIZE=BLOCK_SIZE)
        return out
