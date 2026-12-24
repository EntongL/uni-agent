import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_reduce_kernel(X, MEAN, RSTD, eps, C, R, BLOCK_C: tl.constexpr):
    pid0 = tl.program_id(0)
    NP = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_C)
    cmask = offs < C
    xrow = tl.load(X + pid0 * C + offs, mask=cmask, other=0.0).to(tl.float32)
    mean = tl.sum(xrow, axis=0) / C
    xc = tl.where(cmask, xrow - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / C
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(MEAN + pid0, mean)
    tl.store(RSTD + pid0, rstd)
    # loop the remaining rows so all R rows get stats with a fixed 256-program grid
    for _i in range(1, (R - pid0 + NP - 1) // NP):
        row = pid0 + _i * NP
        xr = tl.load(X + row * C + offs, mask=cmask, other=0.0).to(tl.float32)
        mn = tl.sum(xr, axis=0) / C
        xcc = tl.where(cmask, xr - mn, 0.0)
        vr = tl.sum(xcc * xcc, axis=0) / C
        rs = 1.0 / tl.sqrt(vr + eps)
        tl.store(MEAN + row, mn)
        tl.store(RSTD + row, rs)


@triton.jit
def _gn_normalize_kernel(X, MEAN, RSTD, W, B, Y, C, R, HW,
                         AFFINE: tl.constexpr, BLOCK_C: tl.constexpr):
    pid0 = tl.program_id(0)
    NP = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_C)
    cmask = offs < C
    if AFFINE:
        w = tl.load(W + offs, mask=cmask, other=0.0).to(tl.float32)
        b = tl.load(B + offs, mask=cmask, other=0.0).to(tl.float32)
    mean = tl.load(MEAN + pid0)
    rstd = tl.load(RSTD + pid0)
    xrow = tl.load(X + pid0 * C + offs, mask=cmask, other=0.0).to(tl.float32)
    if AFFINE:
        yrow = (xrow - mean) * rstd * w + b
    else:
        yrow = (xrow - mean) * rstd
    tl.store(Y + pid0 * C * HW + offs * HW, yrow.to(Y.dtype.element_ty), mask=cmask)
    for _i in range(1, (R - pid0 + NP - 1) // NP):
        row = pid0 + _i * NP
        mn = tl.load(MEAN + row)
        rs = tl.load(RSTD + row)
        xr = tl.load(X + row * C + offs, mask=cmask, other=0.0).to(tl.float32)
        if AFFINE:
            yr = (xr - mn) * rs * w + b
        else:
            yr = (xr - mn) * rs
        tl.store(Y + row * C * HW + offs * HW, yr.to(Y.dtype.element_ty), mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, Wd = x.shape
        HW = H * Wd
        R = N * HW
        y = torch.empty_like(x)
        dev = x.device
        BLOCK_C = triton.next_power_of_2(C)
        NUM_PROG = 256
        mean = torch.empty(R, device=dev, dtype=torch.float32)
        rstd = torch.empty(R, device=dev, dtype=torch.float32)
        if self.affine:
            w = self.weight
            b = self.bias
        else:
            w = x
            b = x
        _gn_reduce_kernel[(NUM_PROG,)](
            x, mean, rstd, self.eps, C, R, BLOCK_C=BLOCK_C,
        )
        _gn_normalize_kernel[(NUM_PROG,)](
            x, mean, rstd, w, b, y, C, R, HW,
            AFFINE=self.affine, BLOCK_C=BLOCK_C,
        )
        return y
