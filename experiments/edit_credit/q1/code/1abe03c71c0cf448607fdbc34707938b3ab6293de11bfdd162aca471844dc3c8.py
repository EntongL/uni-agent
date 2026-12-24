import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: per-row (N, C) reduction.  Each program owns one row and produces
# the row mean and row variance (the BatchNorm2d statistics).
# ---------------------------------------------------------------------------
@triton.jit
def _bn_row_stats_kernel(X, SUMS, SQS, HW, BLOCK_SIZE: tl.constexpr):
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
    s = tl.sum(acc, axis=0)
    s2 = tl.sum(acc2, axis=0)
    tl.store(SUMS + row, s)
    tl.store(SQS + row, s2)


# ---------------------------------------------------------------------------
# Kernel 2: fused group statistics.  One program per (N, G); accumulate the
# group sum / sum-of-squares from the per-row BN stats (the BN transform is an
# affine rescale of each row, so its effect on the group mean/variance is
# closed form) and write the group mean / variance.
# ---------------------------------------------------------------------------
@triton.jit
def _group_stats_kernel(SUMS, SQS, W, B, GMEANS, GVAR, HW, G, CPG, C, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // G
    g = pid % G
    gsum = 0.0
    gsumsq = 0.0
    for c in range(g * CPG, (g + 1) * CPG):
        r = n * C + c
        s = tl.load(SUMS + r)
        s2 = tl.load(SQS + r)
        wc = tl.load(W + c)
        bc = tl.load(B + c)
        mu = s / HW
        var = s2 / HW - mu * mu
        std = tl.sqrt(var + 1e-5)
        gsum += (s * wc + bc * HW)
        gsumsq += (s2 * (wc * wc) + 2.0 * s * wc * bc + bc * bc * HW)
    gmean = gsum / (HW * CPG)
    gvar = gsumsq / (HW * CPG) - gmean * gmean
    tl.store(GMEANS + pid, gmean)
    tl.store(GVAR + pid, gvar)


# ---------------------------------------------------------------------------
# Kernel 3: fused per-element transform.  One program per (N, C); loop the HW
# spatial positions and apply the BatchNorm2d rescale followed by the
# GroupNorm normalization.
# ---------------------------------------------------------------------------
@triton.jit
def _fused_normalize_kernel(X, Y, SUMS, SQS, W, B, GMEANS, GVAR, HW, G, CPG, C, N, BLOCK_SIZE: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    g = c // CPG
    wc = tl.load(W + c)
    bc = tl.load(B + c)
    r = n * C + c
    s = tl.load(SUMS + r)
    s2 = tl.load(SQS + r)
    mu = s / HW
    var = s2 / HW - mu * mu
    std = tl.sqrt(var + 1e-5)
    gmean = tl.load(GMEANS + n * G + g)
    gvar = tl.load(GVAR + n * G + g)
    gstd = tl.sqrt(gvar + 1e-5)
    base = X + r * HW
    obase = Y + r * HW
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, HW, BLOCK_SIZE):
        idx = start + offs
        mask = idx < HW
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        bn = (x - mu) * (wc / std) + bc
        gn = (bn - gmean) / gstd
        tl.store(obase + idx, gn.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features)
        self.groupnorm = torch.nn.functional.group_norm
        self.num_groups = num_groups
        self.num_features = num_features
        self.hw = 0

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        CPG = C // self.num_groups
        eps = 1e-5

        x2d = x.reshape(N * C, HW).contiguous()

        # per-row (BatchNorm2d) statistics
        sums = torch.empty(N * C, device=x.device, dtype=torch.float32)
        sqs = torch.empty(N * C, device=x.device, dtype=torch.float32)
        _bn_row_stats_kernel[(N * C,)](x2d, sums, sqs, HW, BLOCK_SIZE=256)

        # group statistics (fused BN + groupnorm)
        gmeans = torch.empty(N * self.num_groups, device=x.device, dtype=torch.float32)
        gvar = torch.empty(N * self.num_groups, device=x.device, dtype=torch.float32)
        _group_stats_kernel[(N * self.num_groups,)](
            sums, sqs, self.batchnorm.weight, self.batchnorm.bias,
            gmeans, gvar, HW, self.num_groups, CPG, C, N, BLOCK_SIZE=16)

        # fused per-element transform
        y = torch.empty_like(x)
        y2d = y.reshape(N * C, HW)
        _fused_normalize_kernel[(N, C)](
            x2d, y2d, sums, sqs, self.batchnorm.weight, self.batchnorm.bias,
            gmeans, gvar, HW, self.num_groups, CPG, C, N, BLOCK_SIZE=256)

        return y
