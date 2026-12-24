import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(X, MEAN, RSTD, eps, C, HW, NUM_PROG, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    cmask = offs < C
    s0 = tl.zeros((BLOCK_C,), tl.float32)
    s1 = tl.zeros((BLOCK_C,), tl.float32)
    for i in range(HW):
        h = i * NUM_PROG + pid
        base = h * C + offs
        m = tl.load(X + base, mask=cmask, other=0.0).to(tl.float32)
        s0 += m
        s1 += m * m
    mean = tl.sum(s0, axis=0) / HW
    var = tl.sum(s1, axis=0) / HW - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(MEAN + pid, mean, mask=cmask)
    tl.store(RSTD + pid, rstd, mask=cmask)


@triton.jit
def _gn_norm_kernel(X, MEAN, RSTD, W, B, Y, C, HW, NUM_PROG, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    cmask = offs < C
    mean = tl.load(MEAN + pid, mask=cmask, other=0.0)
    rstd = tl.load(RSTD + pid, mask=cmask, other=0.0)
    w = tl.load(W + offs, mask=cmask, other=0.0).to(tl.float32)
    b = tl.load(B + offs, mask=cmask, other=0.0).to(tl.float32)
    for i in range(HW):
        h = i * NUM_PROG + pid
        base = h * C + offs
        x = tl.load(X + base, mask=cmask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd * w + b
        tl.store(Y + base, y.to(Y.dtype.element_ty), mask=cmask)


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
        _gn_stats_kernel[(NUM_PROG,)](
            x, mean, rstd, self.eps, C, HW, NUM_PROG, BLOCK_C=BLOCK_C,
        )
        _gn_norm_kernel[(NUM_PROG,)](
            x, mean, rstd, w, b, y, C, HW, NUM_PROG, BLOCK_C=BLOCK_C,
        )
        return y
