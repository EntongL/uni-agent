import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_sinc_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    batch, num_features, height, width,
    eps,
    BLOCK: tl.constexpr,
):
    PI: tl.constexpr = 3.141592653589793
    c = tl.program_id(0)
    plane = height * width
    total = batch * plane
    _sum = tl.zeros([BLOCK], dtype=tl.float32)
    _sumsq = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        b = offs // plane
        rem = offs % plane
        idx = b * (num_features * plane) + c * plane + rem
        val = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        _sum += val
        _sumsq += val * val
    s = tl.sum(_sum)
    ss = tl.sum(_sumsq)
    mean = s / total
    var = ss / total - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + c)
    b_ = tl.load(bias_ptr + c)
    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        b = offs // plane
        rem = offs % plane
        idx = b * (num_features * plane) + c * plane + rem
        val = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        y = (val - mean) * rstd * w + b_
        arg = PI * y
        sv = tl.math.sin(arg)
        out = tl.where(arg == 0, 1.0, sv / arg)
        tl.store(out_ptr + idx, out.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.eps = 1e-5

    def forward(self, x):
        out = torch.empty_like(x)
        batch, num_features, height, width = x.shape
        grid = (num_features,)
        _bn_sinc_kernel[grid](
            x, out, self.weight, self.bias,
            batch, num_features, height, width,
            self.eps,
            BLOCK=1024,
        )
        return out
