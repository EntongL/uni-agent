import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_reduce_kernel(X, MEAN, RSTD, eps, C, HW, N, NUM_PROG, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW

    # mean over HW for this channel c
    acc = 0.0
    for n in tl.range(0, N):
        xbase = X + (n * C + pid) * HW
        x = tl.load(xbase + offs, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(x, axis=0)
    mean = acc / HW

    # variance over HW for this channel c
    acc = 0.0
    for n in tl.range(0, N):
        xbase = X + (n * C + pid) * HW
        x = tl.load(xbase + offs, mask=mask, other=0.0).to(tl.float32)
        xc = tl.where(mask, x - mean, 0.0)
        acc += tl.sum(xc * xc, axis=0)
    var = acc / HW
    rstd = 1.0 / tl.sqrt(var + eps)

    tl.store(MEAN + pid, mean)
    tl.store(RSTD + pid, rstd)


@triton.jit
def _gn_normalize_kernel(X, MEAN, RSTD, W, B, Y, C, HW, N, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW
    c = pid
    mean = tl.load(MEAN + c)
    rstd = tl.load(RSTD + c)
    w = tl.load(W + c).to(tl.float32)
    b = tl.load(B + c).to(tl.float32)
    for n in tl.range(0, N):
        xbase = X + (n * C + c) * HW
        ybase = Y + (n * C + c) * HW
        x = tl.load(xbase + offs, mask=mask, other=0.0).to(tl.float32)
        y = ((x - mean) * rstd * w + b).to(x.dtype)
        tl.store(ybase + offs, y, mask=mask)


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
        y = torch.empty_like(x)

        BLOCK_HW = triton.next_power_of_2(HW)
        dev = x.device
        mean = torch.empty(C, device=dev, dtype=torch.float32)
        rstd = torch.empty(C, device=dev, dtype=torch.float32)
        if self.affine:
            w = self.weight
            b = self.bias
        else:
            w = x
            b = x

        _gn_reduce_kernel[(C,)](
            x, mean, rstd, self.eps, C, HW, N, C, BLOCK_HW=BLOCK_HW,
        )
        _gn_normalize_kernel[(C,)](
            x, mean, rstd, w, b, y, C, HW, N, BLOCK_HW=BLOCK_HW,
        )
        return y
