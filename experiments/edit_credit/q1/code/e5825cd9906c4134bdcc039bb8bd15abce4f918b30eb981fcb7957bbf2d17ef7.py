import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_reduce_kernel(X, M, S2, HW, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    s1 = 0.0
    s2 = 0.0
    for start in range(pid * BLOCK_SIZE, total, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        v = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        s1 += tl.sum(v, axis=0)
        s2 += tl.sum(v * v, axis=0)
    tl.atomic_add(M + pid, s1)
    tl.atomic_add(S2 + pid, s2)


@triton.jit
def _bn2d_apply_kernel(X, Out, M, S2, Weight, Bias, HW, N, eps, affine, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.program_id(1)
    HWi = HW
    total = N * HWi
    sum1 = tl.load(M + pid)
    sum2 = tl.load(S2 + pid)
    mean = sum1 / total
    E2 = sum2 / total
    var = (E2 - mean * mean) * (total / (total - 1.0))
    rstd = 1.0 / tl.sqrt(var + eps)
    if affine:
        weight = tl.load(Weight + c)
        bias = tl.load(Bias + c)
    else:
        weight = 1.0
        bias = 0.0
    for start in range(pid * BLOCK_SIZE, total, tl.num_programs(0) * BLOCK_SIZE):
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
        NPROG = 256
        BLOCK_SIZE = 1024
        M = torch.zeros(NPROG, device=x.device, dtype=torch.float32)
        S2 = torch.zeros(NPROG, device=x.device, dtype=torch.float32)
        _bn2d_reduce_kernel[(NPROG,)](x, M, S2, HW, total, BLOCK_SIZE=BLOCK_SIZE)
        _bn2d_apply_kernel[(NPROG, C)](x, out, M, S2, self.batch_norm.weight, self.batch_norm.bias,
                                       HW, N, self.eps, self.affine, BLOCK_SIZE=BLOCK_SIZE)
        return out
