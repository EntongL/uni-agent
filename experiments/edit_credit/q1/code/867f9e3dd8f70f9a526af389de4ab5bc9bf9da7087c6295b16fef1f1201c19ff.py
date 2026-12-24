import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_reduce_kernel(X, MEAN, RSTD, eps, C, HW, N, NUM_PROG, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C

    # mean over C for this spatial row (n, hw)
    acc = 0.0
    for c in tl.range(0, C):
        xv = tl.load(X + (pid * C + c), mask=mask, other=0.0).to(tl.float32)
        acc += xv
    mean = acc / C

    # variance over C for this spatial row (n, hw)
    acc = 0.0
    for c in tl.range(0, C):
        xv = tl.load(X + (pid * C + c), mask=mask, other=0.0).to(tl.float32)
        xc = tl.where(mask, xv - mean, 0.0)
        acc += xc * xc
    var = acc / C
    rstd = 1.0 / tl.sqrt(var + eps)

    tl.store(MEAN + pid, mean)
    tl.store(RSTD + pid, rstd)


@triton.jit
def _gn_normalize_kernel(X, MEAN, RSTD, W, B, Y, C, HW, N, NUM_PROG, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    mean = tl.load(MEAN + pid)
    rstd = tl.load(RSTD + pid)

    for c in tl.range(0, C):
        xv = tl.load(X + (pid * C + c), mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + c, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(B + c, mask=mask, other=0.0).to(tl.float32)
        yv = (xv - mean) * rstd * w + b
        tl.store(Y + (pid * C + c), yv.to(Y.dtype.element_ty), mask=mask)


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

        BLOCK_C = triton.next_power_of_2(C)
        NUM_PROG = 256
        dev = x.device
        mean = torch.empty(R, device=dev, dtype=torch.float32)
        rstd = torch.empty(R, device=dev, dtype=torch.float32)
        if self.affine:
            w = self.weight
            b = self.bias
        else:
            w = x
            b = x

        _gn_reduce_kernel[(NUM_PROG,)](
            x, mean, rstd, self.eps, C, HW, N, NUM_PROG, BLOCK_C=BLOCK_C,
        )
        _gn_normalize_kernel[(NUM_PROG,)](
            x, mean, rstd, w, b, y, C, HW, N, NUM_PROG, BLOCK_C=BLOCK_C,
        )
        return y
