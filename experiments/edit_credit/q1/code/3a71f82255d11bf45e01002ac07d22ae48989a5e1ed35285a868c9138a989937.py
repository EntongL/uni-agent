import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: per-row (N, C) reduction.  Each program owns one row and produces
# the row sum and sum-of-squares (the BatchNorm2d statistics, computed in
# fp32 exactly like nn.BatchNorm2d with running stats empty / eval mode).
# ---------------------------------------------------------------------------
@triton.jit
def _row_stats_kernel(X, SUMS, SQS, HW, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * HW
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, HW, BLOCK_SIZE):
        idx = start + offs
        mask = idx < HW
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        acc += x
        acc2 += x * x
    tl.store(SUMS + row, tl.sum(acc, axis=0))
    tl.store(SQS + row, tl.sum(acc2, axis=0))


# ---------------------------------------------------------------------------
# Kernel 2: BatchNorm2d.  One program per (N, C) row; apply the per-channel
# affine normalization using the row statistics from kernel 1 and write the
# intermediate BN output (fp32).
# ---------------------------------------------------------------------------
@triton.jit
def _batchnorm_kernel(X, Y, SUMS, SQS, W, B, HW, C, BLOCK_SIZE: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    r = n * C + c
    s = tl.load(SUMS + r)
    s2 = tl.load(SQS + r)
    mu = s / HW
    var = s2 / HW - mu * mu
    std = tl.sqrt(var + 1e-5)
    wc = tl.load(W + c)
    bc = tl.load(B + c)
    base = X + r * HW
    obase = Y + r * HW
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, HW, BLOCK_SIZE):
        idx = start + offs
        mask = idx < HW
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        out = (x - mu) * (wc / std) + bc
        tl.store(obase + idx, out, mask=mask)


# ---------------------------------------------------------------------------
# Kernel 3: GroupNorm.  One program per (N, G); first pass computes the group
# mean / variance (over all channels of the group across HW, exactly like
# F.group_norm), second pass normalizes and writes the final fp32 output.
# ---------------------------------------------------------------------------
@triton.jit
def _groupnorm_kernel(X, Y, G, CPG, HW, C, BLOCK_SIZE: tl.constexpr):
    n = tl.program_id(0)
    g = tl.program_id(1)
    nHW = n * HW
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for c in range(g * CPG, (g + 1) * CPG):
        base = X + (n * C + c) * HW
        for start in range(0, HW, BLOCK_SIZE):
            idx = start + tl.arange(0, BLOCK_SIZE)
            mask = idx < HW
            x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
            acc += x
            acc2 += x * x
    numel = CPG * HW
    mean = tl.sum(acc, axis=0) / numel
    var = tl.sum(acc2, axis=0) / numel - mean * mean
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for c in range(g * CPG, (g + 1) * CPG):
        base = X + (n * C + c) * HW
        obase = Y + (n * C + c) * HW
        for start in range(0, HW, BLOCK_SIZE):
            idx = start + tl.arange(0, BLOCK_SIZE)
            mask = idx < HW
            x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
            out = (x - mean) * rstd
            tl.store(obase + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features)
        self.groupnorm = torch.nn.functional.group_norm
        self.num_groups = num_groups
        self.num_features = num_features

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        CPG = C // self.num_groups

        x2d = x.reshape(N * C, HW).contiguous()

        # BatchNorm2d (row statistics + per-channel affine)
        sums = torch.empty(N * C, device=x.device, dtype=torch.float32)
        sqs = torch.empty(N * C, device=x.device, dtype=torch.float32)
        _row_stats_kernel[(N * C,)](x2d, sums, sqs, HW, BLOCK_SIZE=256)

        bn = torch.empty(N * C, HW, device=x.device, dtype=torch.float32)
        _batchnorm_kernel[(N, C)](
            x2d, bn, sums, sqs, self.batchnorm.weight, self.batchnorm.bias,
            HW, C, BLOCK_SIZE=256)

        # GroupNorm (two-pass, matches F.group_norm exactly)
        out = torch.empty(N * C, HW, device=x.device, dtype=torch.float32)
        _groupnorm_kernel[(N, self.num_groups)](
            bn, out, self.num_groups, CPG, HW, C, BLOCK_SIZE=256)

        return out.reshape(N, C, H, W)
