import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_prod_kernel(x_ptr, weight_ptr, bias_ptr,
                      running_mean_ptr, running_var_ptr,
                      out_ptr,
                      HW,
                      eps, momentum,
                      track_running_stats,
                      C: tl.constexpr,
                      BLK: tl.constexpr):
    b = tl.program_id(0)
    xbase = x_ptr + b * (C * HW)
    offs = tl.arange(0, BLK)
    cidx = tl.arange(0, C)

    # Pass 1: per-channel sum and sum-of-squares over the spatial dims (H*W).
    sum_c = tl.zeros((C,), dtype=tl.float32)
    sumsq_c = tl.zeros((C,), dtype=tl.float32)
    for i in range(0, HW, BLK):
        mm = (i + offs) < HW
        for c in tl.static_range(0, C):
            v = tl.load(xbase + c * HW + i + offs, mask=mm, other=0.0).to(tl.float32)
            one = (cidx == c).to(tl.float32)
            sum_c += one * tl.sum(v)
            sumsq_c += one * tl.sum(v * v)

    mean = sum_c / HW
    var = sumsq_c / HW - mean * mean
    if HW > 1:
        var = var * HW / (HW - 1)  # unbiased variance, matching BatchNorm2d train mode
    rstd = tl.rsqrt(var + eps)

    # Pass 2: normalize, apply affine, then accumulate the product over channels.
    for i in range(0, HW, BLK):
        mm = (i + offs) < HW
        acc = tl.zeros((BLK,), dtype=tl.float32)
        for c in tl.static_range(0, C):
            v = tl.load(xbase + c * HW + i + offs, mask=mm, other=0.0).to(tl.float32)
            w = tl.load(weight_ptr + c)
            bpar = tl.load(bias_ptr + c)
            mu = tl.sum(tl.where(cidx == c, mean, 0.0))
            rs = tl.sum(tl.where(cidx == c, rstd, 0.0))
            y = (v - mu) * rs * w + bpar
            if c == 0:
                acc = y
            else:
                acc = acc * y
        tl.store(out_ptr + b * HW + i + offs, acc.to(out_ptr.dtype.element_ty), mask=mm)

    # Running stats update (in-place, matching torch momentum semantics).
    if track_running_stats:
        for c in tl.static_range(0, C):
            mu = tl.sum(tl.where(cidx == c, mean, 0.0))
            varb = tl.sum(tl.where(cidx == c, var, 0.0))
            rm = tl.load(running_mean_ptr + c)
            rv = tl.load(running_var_ptr + c)
            tl.store(running_mean_ptr + c, (1.0 - momentum) * rm + momentum * mu)
            tl.store(running_var_ptr + c, (1.0 - momentum) * rv + momentum * varb)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty(B, 1, H, W, device=x.device, dtype=x.dtype)
        BLK = 128
        _bn2d_prod_kernel[(B,)](
            x, self.weight, self.bias,
            self.running_mean, self.running_var,
            out,
            HW, self.eps, self.momentum,
            self.track_running_stats,
            C, BLK=BLK,
        )
        return out
