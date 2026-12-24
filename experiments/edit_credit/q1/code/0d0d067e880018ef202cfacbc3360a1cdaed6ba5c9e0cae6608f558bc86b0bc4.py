import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(X, W, B, Y, HW, eps, AFFINE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_n = tl.program_id(1)
    base = (pid_n * tl.num_programs(0) + pid_c) * HW
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    x = tl.load(X + base + offs, mask=mask, other=0.0)
    x = x.to(tl.float32)
    mean = tl.sum(x) / HW
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc) / HW
    rstd = 1.0 / tl.sqrt(var + eps)
    xn = xc * rstd
    if AFFINE:
        w = tl.load(W + pid_c).to(tl.float32)
        b = tl.load(B + pid_c).to(tl.float32)
        xn = xn * w + b
    tl.store(Y + base + offs, xn.to(Y.dtype.element_ty), mask=mask)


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
        x = x.contiguous()
        y = torch.empty_like(x)
        grid = (C, N)
        BLOCK_SIZE = triton.next_power_of_2(HW)
        if self.affine:
            _gn_kernel[grid](x, self.weight, self.bias, y, HW, self.eps, True, BLOCK_SIZE=BLOCK_SIZE)
        else:
            _gn_kernel[grid](x, x, x, y, HW, self.eps, False, BLOCK_SIZE=BLOCK_SIZE)
        return y
