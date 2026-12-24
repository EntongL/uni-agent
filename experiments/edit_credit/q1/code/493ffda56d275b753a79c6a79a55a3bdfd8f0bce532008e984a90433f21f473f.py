import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm2d_kernel(X, Weight, Bias, Out, HW, C, eps, BLOCK_HW: tl.constexpr):
    c = tl.program_id(0)
    # compute mean and variance over HW for channel c
    base = c * HW
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for start in range(0, HW, BLOCK_HW):
        offs = start + tl.arange(0, BLOCK_HW)
        mask = offs < HW
        v = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(v)
        total_sq += tl.sum(v * v)
    mean = total / HW
    var = total_sq / HW - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(Weight + c).to(tl.float32)
    b = tl.load(Bias + c).to(tl.float32)
    # normalize and apply addcmul: y + y*y
    for start in range(0, HW, BLOCK_HW):
        offs = start + tl.arange(0, BLOCK_HW)
        mask = offs < HW
        v = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
        out = y + y * y
        tl.store(Out + base + offs, out.to(X.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        c = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        grid = (c,)
        _batchnorm2d_kernel[grid](
            x, self.weight, self.bias, out, hw, c, self.eps,
            BLOCK_HW=1024,
        )
        return out
