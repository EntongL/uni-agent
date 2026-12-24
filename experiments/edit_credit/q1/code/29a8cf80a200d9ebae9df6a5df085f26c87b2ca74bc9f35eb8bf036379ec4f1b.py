import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _p1(X, X2, total, GRID: tl.constexpr, TILE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    m = offs < total
    x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(X2 + offs, x * x, mask=m)


@triton.jit
def _p2(X, X2, SUM, HW, total, GRID: tl.constexpr, TILE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    m = offs < total
    g = tl.where(m, offs // HW, 0)
    xs = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
    x2s = tl.load(X2 + offs, mask=m, other=0.0).to(tl.float32)
    tl.atomic_add(SUM + g * 2, xs, mask=m)
    tl.atomic_add(SUM + g * 2 + 1, x2s, mask=m)


@triton.jit
def _p3(X, SUM, RSTD, Z, HW, eps, total, GRID: tl.constexpr, TILE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    m = offs < total
    g = tl.where(m, offs // HW, 0)
    n = tl.load(SUM + g * 2, mask=m, other=1.0)
    e2 = tl.load(SUM + g * 2 + 1, mask=m, other=0.0)
    mean = n / HW
    var = e2 / HW - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(RSTD + g, rstd, mask=m)
    x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
    z = (x - mean) * rstd
    tl.store(Z + offs, z, mask=m)


@triton.jit
def _p4(Z, W, B, Y, HW, C, total, AFFINE: tl.constexpr, GRID: tl.constexpr, TILE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    m = offs < total
    z = tl.load(Z + offs, mask=m, other=0.0).to(tl.float32)
    if AFFINE:
        g = tl.where(m, (offs // HW) % C, 0)
        w = tl.load(W + g, mask=m, other=1.0).to(tl.float32)
        b = tl.load(B + g, mask=m, other=0.0).to(tl.float32)
        y = z * w + b
    else:
        y = z
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        total = N * C
        dev = x.device
        x = x.contiguous()
        y = torch.empty_like(x)
        total_elems = total * HW
        GRID = 256
        TILE = 512
        ntiles = triton.cdiv(total_elems, TILE)
        X2 = torch.empty((total_elems,), dtype=torch.float32, device=dev)
        SUM = torch.zeros((total * 2,), dtype=torch.float32, device=dev)
        RSTD = torch.empty((total,), dtype=torch.float32, device=dev)
        Z = torch.empty((total_elems,), dtype=torch.float32, device=dev)
        _p1[(ntiles,)](x, X2, total_elems, GRID=GRID, TILE=TILE)
        _p2[(ntiles,)](x, X2, SUM, HW, total_elems, GRID=GRID, TILE=TILE)
        _p3[(ntiles,)](x, SUM, RSTD, Z, HW, self.eps, total_elems, GRID=GRID, TILE=TILE)
        if self.affine:
            _p4[(ntiles,)](Z, self.weight, self.bias, y, HW, C, total_elems, True, GRID=GRID, TILE=TILE)
        else:
            _p4[(ntiles,)](Z, Z, Z, y, HW, C, total_elems, False, GRID=GRID, TILE=TILE)
        return y
