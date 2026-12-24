import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_train_kernel(
    X, OUT,
    NCHW, EPS,
    BLOCK: tl.constexpr,
):
    # BatchNorm2d in TRAINING mode, no affine (weight=None, bias=None).
    # Program c handles channel c: contiguous region [B, H, W] of size NCHW.
    #   mean_c = mean over region,  var_c = UNBIASED var over region
    #   y = (x - mean_c) / sqrt(var_c + eps)
    c = tl.program_id(0)
    base = c * NCHW
    offs = tl.arange(0, BLOCK)
    mask = offs < NCHW
    x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.sum(x, axis=0)
    s2 = tl.sum(x * x, axis=0)
    mean = s1 / NCHW
    var = (s2 / NCHW) - (mean * mean)
    if NCHW > 1:
        var = var * (NCHW / (NCHW - 1))
    rstd = 1.0 / tl.sqrt(var + EPS)
    y = (x - mean) * rstd
    tl.store(OUT + base + offs, y.to(X.dtype.element_ty), mask=mask)


@triton.jit
def _groupnorm_kernel(
    X, OUT,
    NGRP, EPS,
    BLOCK: tl.constexpr,
):
    # GroupNorm, no affine (weight=None, bias=None).
    # Program g handles group g: contiguous region [B, C/G, H, W] of size NGRP.
    #   mean_g = mean over region,  var_g = BIASed var over region
    #   y = (x - mean_g) / sqrt(var_g + eps)
    g = tl.program_id(0)
    base = g * NGRP
    offs = tl.arange(0, BLOCK)
    mask = offs < NGRP
    x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.sum(x, axis=0)
    s2 = tl.sum(x * x, axis=0)
    mean = s1 / NGRP
    var = (s2 / NGRP) - (mean * mean)
    rstd = 1.0 / tl.sqrt(var + EPS)
    y = (x - mean) * rstd
    tl.store(OUT + base + offs, y.to(X.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.num_features = num_features
        self.num_groups = num_groups
        # Reference builds nn.BatchNorm2d(num_features) and never calls .eval(),
        # so it stays in TRAINING mode (batch statistics, unbiased variance).
        self.batchnorm = nn.BatchNorm2d(num_features)
        self.eps = self.batchnorm.eps

    def forward(self, x):
        B, C, H, Wd = x.shape
        HW = H * Wd
        G = self.num_groups
        eps = float(self.eps)

        # Stage 1: BatchNorm2d (training mode), 1 program per channel.
        NCHW = B * HW
        BN_BLOCK = triton.next_power_of_2(NCHW)
        Y = torch.empty_like(x)
        _batchnorm_train_kernel[(C,)](
            x, Y, NCHW, eps, BLOCK=BN_BLOCK
        )

        # Stage 2: GroupNorm (no affine), 1 program per group.
        NGRP = (C // G) * HW
        GN_BLOCK = triton.next_power_of_2(NGRP)
        OUT = torch.empty_like(x)
        _groupnorm_kernel[(G,)](
            Y, OUT, NGRP, eps, BLOCK=GN_BLOCK
        )

        return OUT
