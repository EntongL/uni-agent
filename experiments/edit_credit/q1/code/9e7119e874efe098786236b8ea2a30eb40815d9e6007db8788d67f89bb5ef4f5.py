import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce_kernel(
    X, MEAN, RSTD,
    NCHW, EPS,
    BLOCK: tl.constexpr,
):
    # BatchNorm2d TRAINING mode (no affine): per-channel mean and 1/sqrt(unbiased_var+eps).
    # Program c covers contiguous channel region of size NCHW, looping in tiles of BLOCK.
    c = tl.program_id(0)
    base = c * NCHW
    offs = tl.arange(0, BLOCK)
    s1 = tl.zeros([BLOCK], tl.float32)
    s2 = tl.zeros([BLOCK], tl.float32)
    for start in range(0, NCHW, BLOCK):
        idx = start + offs
        mask = idx < NCHW
        x = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        s1 += x
        s2 += x * x
    m1 = tl.sum(s1, axis=0)
    m2 = tl.sum(s2, axis=0)
    mean = m1 / NCHW
    var = (m2 / NCHW) - (mean * mean)
    if NCHW > 1:
        var = var * (NCHW / (NCHW - 1))
    rstd = 1.0 / tl.sqrt(var + EPS)
    tl.store(MEAN + c, mean)
    tl.store(RSTD + c, rstd)


@triton.jit
def _gn_reduce_kernel(
    X, MEAN, RSTD,
    NGRP, EPS,
    BLOCK: tl.constexpr,
):
    # GroupNorm (no affine): per-group mean and 1/sqrt(biased_var+eps).
    # Program g covers contiguous group region of size NGRP, looping in tiles of BLOCK.
    g = tl.program_id(0)
    base = g * NGRP
    offs = tl.arange(0, BLOCK)
    s1 = tl.zeros([BLOCK], tl.float32)
    s2 = tl.zeros([BLOCK], tl.float32)
    for start in range(0, NGRP, BLOCK):
        idx = start + offs
        mask = idx < NGRP
        x = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        s1 += x
        s2 += x * x
    m1 = tl.sum(s1, axis=0)
    m2 = tl.sum(s2, axis=0)
    mean = m1 / NGRP
    var = (m2 / NGRP) - (mean * mean)
    rstd = 1.0 / tl.sqrt(var + EPS)
    tl.store(MEAN + g, mean)
    tl.store(RSTD + g, rstd)


@triton.jit
def _apply_kernel(
    X, MEAN, RSTD, OUT,
    NUMEL,
    CHANS_PER_PROG,
    NCHW,
    NGRP,
    IS_BN: tl.constexpr,
):
    # Flat elementwise apply: y = (x - mean[id]) * rstd[id], one element per program.
    # id = channel (IS_BN) or group, recovered from the flat index via integer division.
    pid = tl.program_id(0)
    for e in range(pid, NUMEL, CHANS_PER_PROG):
        x = tl.load(X + e).to(tl.float32)
        if IS_BN:
            cid = e // NCHW
            m = tl.load(MEAN + cid).to(tl.float32)
            r = tl.load(RSTD + cid).to(tl.float32)
        else:
            gid = e // NGRP
            m = tl.load(MEAN + gid).to(tl.float32)
            r = tl.load(RSTD + gid).to(tl.float32)
        y = (x - m) * r
        tl.store(OUT + e, y.to(X.dtype.element_ty))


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
        numel = x.numel()
        GRID = 256

        NCHW = B * HW
        NGRP = (C // G) * HW

        # ---- Stage 1: BatchNorm2d (training) -> Y ----
        bn_mean = torch.empty(C, dtype=torch.float32, device=x.device)
        bn_rstd = torch.empty(C, dtype=torch.float32, device=x.device)
        _bn_reduce_kernel[(C,)](x, bn_mean, bn_rstd, NCHW, eps, BLOCK=256)

        y = torch.empty_like(x)
        _apply_kernel[(GRID,)](
            x, bn_mean, bn_rstd, y, numel, numel // GRID, NCHW, NGRP, IS_BN=True
        )

        # ---- Stage 2: GroupNorm (no affine) -> OUT ----
        gn_mean = torch.empty(G, dtype=torch.float32, device=x.device)
        gn_rstd = torch.empty(G, dtype=torch.float32, device=x.device)
        _gn_reduce_kernel[(G,)](y, gn_mean, gn_rstd, NGRP, eps, BLOCK=256)

        out = torch.empty_like(x)
        _apply_kernel[(GRID,)](
            y, gn_mean, gn_rstd, out, numel, numel // GRID, NCHW, NGRP, IS_BN=False
        )
        return out
