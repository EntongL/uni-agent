import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_reduce_kernel(X, MEAN, RSTD, eps, C, R, K, BLOCK_C: tl.constexpr):
    pid0 = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    cmask = offs < C
    for i in tl.static_range(K):
        row = pid0 + i * 256
        xr = tl.load(X + row * C + offs, mask=(row < R) & cmask, other=0.0).to(tl.float32)
        mn = tl.sum(xr, axis=0) / C
        xc = tl.where(cmask, xr - mn, 0.0)
        vr = tl.sum(xc * xc, axis=0) / C
        rs = 1.0 / tl.sqrt(vr + eps)
        tl.store(MEAN + row, mn, mask=(row < R))
        tl.store(RSTD + row, rs, mask=(row < R))


@triton.jit
def _gn_normalize_kernel(X, MEAN, RSTD, W, B, Y, C, R, HW, K,
                         AFFINE: tl.constexpr, BLOCK_C: tl.constexpr):
    pid0 = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    cmask = offs < C
    if AFFINE:
        w = tl.load(W + offs, mask=cmask, other=0.0).to(tl.float32)
        b = tl.load(B + offs, mask=cmask, other=0.0).to(tl.float32)
    for i in tl.static_range(K):
        row = pid0 + i * 256
        mn = tl.load(MEAN + row, mask=(row < R), other=0.0)
        rs = tl.load(RSTD + row, mask=(row < R), other=0.0)
        xr = tl.load(X + row * C + offs, mask=(row < R) & cmask, other=0.0).to(tl.float32)
        if AFFINE:
            yr = (xr - mn) * rs * w + b
        else:
            yr = (xr - mn) * rs
        tl.store(Y + row * C * HW + offs * HW, yr.to(Y.dtype.element_ty),
                 mask=(row < R) & cmask)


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
        K = triton.cdiv(R, NUM_PROG)
        mean = torch.empty(R, device=dev, dtype=torch.float32)
        rstd = torch.empty(R, device=dev, dtype=torch.float32)
        if self.affine:
            w = self.weight
            b = self.bias
        else:
            w = x
            b = x
        _gn_reduce_kernel[(NUM_PROG,)](
            x, mean, rstd, self.eps, C, R, K, BLOCK_C=BLOCK_C,
        )
        _gn_normalize_kernel[(NUM_PROG,)](
            x, mean, rstd, w, b, y, C, R, HW, K,
            AFFINE=self.affine, BLOCK_C=BLOCK_C,
        )
        return y
