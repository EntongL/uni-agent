import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_prod_kernel(x_ptr, weight_ptr, bias_ptr,
                      out_ptr,
                      HW,
                      eps,
                      C: tl.constexpr,
                      BLK: tl.constexpr):
    b = tl.program_id(0)
    xbase = x_ptr + b * (C * HW)
    offs = tl.arange(0, BLK)
    cidx = tl.arange(0, C)

    # Pass 1: per-channel mean and biased variance over the spatial dims (H*W).
    # Normalization uses the biased variance, matching torch.nn.BatchNorm2d train mode.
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty(B, 1, H, W, device=x.device, dtype=x.dtype)
        BLK = 128
        _bn2d_prod_kernel[(B,)](
            x, self.weight, self.bias,
            out,
            HW, self.eps,
            C, BLK=BLK,
        )
        return out
