import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(
    X, W, B, OUT,
    N, C, SP,
    EPS,
    AFFINE,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    # contiguous memory layout (N, C, SP); one program per (n, c) pair
    base = pid.to(tl.int64) * SP
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < SP
    ptr = X + base + offs
    x = tl.load(ptr, mask=mask, other=0.0)
    x = x.to(tl.float32)
    mean = tl.sum(x, 0) / SP
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / SP
    rstd = tl.rsqrt(var + EPS)
    y = xc * rstd
    if AFFINE:
        w = tl.load(W + pid)
        b = tl.load(B + pid)
        y = y * w + b
    out = y.to(X.dtype.element_ty)
    optr = OUT + base + offs
    tl.store(optr, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_groups = num_features
        self.num_channels = num_features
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
        N, C = x.shape[0], x.shape[1]
        SP = x.numel() // (N * C)
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(SP)
        _groupnorm_kernel[(N * C,)](
            x, self.weight, self.bias, out,
            N, C, SP, self.eps, self.affine,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
