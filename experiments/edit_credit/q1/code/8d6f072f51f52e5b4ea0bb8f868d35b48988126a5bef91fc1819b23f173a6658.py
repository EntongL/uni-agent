import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
               C, HW, eps,
               AFFINE: tl.constexpr,
               BLK: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C

    base = (n * C + c).to(tl.int64) * HW
    offs = tl.arange(0, BLK)
    mask = offs < HW

    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x) / HW
    xc = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32) - mean
    var = tl.sum(xc * xc) / HW
    rstd = tl.rsqrt(var + eps)

    xn = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    y = (xn - mean) * rstd
    if AFFINE:
        w = tl.load(w_ptr + c)
        bb = tl.load(b_ptr + c)
        y = y * w + bb
    tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        BLK = 32
        _gn_kernel[(N * C,)](x, self.weight, self.bias, out,
                             C, HW, self.eps,
                             AFFINE=self.affine, BLK=BLK)
        return out
