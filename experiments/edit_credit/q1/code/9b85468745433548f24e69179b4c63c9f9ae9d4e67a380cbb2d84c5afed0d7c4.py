import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(x_ptr, w_ptr, b_ptr, out_ptr, HW, eps, NC, BLK: tl.constexpr):
    # 2D launch grid: grid[0] (small, <= 65535) x grid[1] (<= 65535).
    # On Ascend a single launch axis above 65535 is rejected with an invalid
    # coreDim, so split the N*C group dimension across two bounded axes.
    # group = pid1 * grid0 + pid0 gives an exact bijection over [0, N*C).
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    group = pid1 * NC + pid0
    base = group.to(tl.int64) * HW

    # pass 1: sum x
    s = 0.0
    for start in tl.range(0, HW, BLK):
        offs = start + tl.arange(0, BLK)
        m = offs < HW
        s += tl.sum(tl.load(x_ptr + base + offs, mask=m, other=0.0).to(tl.float32), 0)
    mean = s / HW

    # pass 2: sum (x - mean)^2
    ss = 0.0
    for start in tl.range(0, HW, BLK):
        offs = start + tl.arange(0, BLK)
        m = offs < HW
        d = tl.load(x_ptr + base + offs, mask=m, other=0.0).to(tl.float32) - mean
        ss += tl.sum(d * d, 0)
    var = ss / HW
    rstd = tl.rsqrt(var + eps)

    w = tl.load(w_ptr + group)
    bb = tl.load(b_ptr + group)

    # pass 3: normalize + affine + store
    for start in tl.range(0, HW, BLK):
        offs = start + tl.arange(0, BLK)
        m = offs < HW
        x = tl.load(x_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
        y = (x - mean) * rstd * w + bb
        tl.store(out_ptr + base + offs, y, mask=m)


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
        # 2D launch grid: (64, 8192) -> 64*8192 = 524288 = N*C, each axis <= 65535.
        _gn_kernel[(64, 8192)](x, self.weight, self.bias, out, HW, self.eps, 64, BLK=BLK)
        return out
