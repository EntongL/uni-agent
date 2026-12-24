import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
               HW, eps,
               AFFINE: tl.constexpr,
               BLK: tl.constexpr,
               NB: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    nb = pid_n * tl.num_programs(1) + pid_c
    base = nb.to(tl.int64) * HW
    out_base = base

    # ---- pass 1: sum x over the whole channel (only BLK elems live at once)
    s = tl.zeros((BLK,), tl.float32)
    for b in tl.static_range(NB):
        offs = b * BLK + tl.arange(0, BLK)
        x = tl.load(x_ptr + base + offs, mask=offs < HW, other=0.0).to(tl.float32)
        s += x
    mean = tl.sum(s, 0) / HW

    # ---- pass 2: sum (x-mean)^2
    ss = tl.zeros((BLK,), tl.float32)
    for b in tl.static_range(NB):
        offs = b * BLK + tl.arange(0, BLK)
        x = tl.load(x_ptr + base + offs, mask=offs < HW, other=0.0).to(tl.float32)
        d = x - mean
        ss += d * d
    var = tl.sum(ss, 0) / HW
    rstd = tl.rsqrt(var + eps)

    if AFFINE:
        w = tl.load(w_ptr + pid_c)
        bb = tl.load(b_ptr + pid_c)

    # ---- pass 3: normalize + affine + store (per block)
    for b in tl.static_range(NB):
        offs = b * BLK + tl.arange(0, BLK)
        x = tl.load(x_ptr + base + offs, mask=offs < HW, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        if AFFINE:
            y = y * w + bb
        tl.store(out_ptr + out_base + offs, y, mask=offs < HW)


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
        BLK = 16
        NB = triton.cdiv(HW, BLK)
        _gn_kernel[(N, C)](x, self.weight, self.bias, out,
                           HW, self.eps,
                           AFFINE=self.affine, BLK=BLK, NB=NB)
        return out
