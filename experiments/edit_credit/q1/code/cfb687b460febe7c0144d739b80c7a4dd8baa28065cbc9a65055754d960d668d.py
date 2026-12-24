import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
               HW, eps,
               AFFINE: tl.constexpr,
               BLK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    base = (pid_n * tl.num_programs(1) + pid_c).to(tl.int64) * HW
    out_base = (pid_n * tl.num_programs(1) + pid_c).to(tl.int64) * HW

    # pass 1: mean
    s = 0.0
    for start in tl.range(0, HW, BLK):
        offs = start + tl.arange(0, BLK)
        mask = offs < HW
        s += tl.sum(tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32))
    mean = s / HW

    # pass 2: var
    ss = 0.0
    for start in tl.range(0, HW, BLK):
        offs = start + tl.arange(0, BLK)
        mask = offs < HW
        xc = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32) - mean
        ss += tl.sum(xc * xc)
    var = ss / HW
    rstd = tl.rsqrt(var + eps)

    if AFFINE:
        w = tl.load(w_ptr + pid_c)
        bb = tl.load(b_ptr + pid_c)

    # pass 3: normalize + affine + store
    for start in tl.range(0, HW, BLK):
        offs = start + tl.arange(0, BLK)
        mask = offs < HW
        xn = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        y = (xn - mean) * rstd
        if AFFINE:
            y = y * w + bb
        tl.store(out_ptr + out_base + offs, y, mask=mask)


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
        _gn_kernel[(N, C)](x, self.weight, self.bias, out,
                           HW, self.eps,
                           AFFINE=self.affine, BLK=BLK)
        return out
