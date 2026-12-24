import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(x_ptr, w_ptr, b_ptr, out_ptr, HW, eps, V: tl.constexpr):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * HW

    # One-shot masked vector load sized to a bounded width V (power of 2).
    # A large loop-tile reduction makes the compiler materialize a huge thread
    # group (num_warps * warp_size) that overflows Ascend's 65535 coreDim bound;
    # a bounded one-shot vector keeps the per-program coreDim <= 65535.
    offs = tl.arange(0, V)
    m = offs < HW
    x = tl.load(x_ptr + base + offs, mask=m, other=0.0).to(tl.float32)

    valid = m.to(tl.float32)
    cnt = tl.sum(valid, 0)

    # pass 1: mean
    mean = tl.sum(x, 0) / cnt

    # pass 2: variance (masked lanes excluded via where so sums stay exact)
    d = tl.where(m, x - mean, 0.0)
    var = tl.sum(d * d, 0) / cnt
    rstd = tl.rsqrt(var + eps)

    w = tl.load(w_ptr + pid)
    bb = tl.load(b_ptr + pid)

    # pass 3: normalize + affine + store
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
        # Next power of two >= HW, capped at a bounded vector width.
        V = max(2, 1 << (HW - 1).bit_length())
        V = min(V, 1024)
        _gn_kernel[(N * C,)](x, self.weight, self.bias, out, HW, self.eps, V=V)
        return out
