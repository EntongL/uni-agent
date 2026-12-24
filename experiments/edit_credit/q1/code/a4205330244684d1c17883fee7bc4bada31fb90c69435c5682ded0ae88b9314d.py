import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_clamp_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, C, H, W, eps,
    BLOCK_HW: tl.constexpr,
):
    c = tl.program_id(0)
    hw = H * W
    # compute mean and variance over the spatial dims for this channel
    base = x_ptr + c * hw
    total = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for start in range(0, hw, BLOCK_HW):
        offs = start + tl.arange(0, BLOCK_HW)
        mask = offs < hw
        v = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(v)
        total_sq += tl.sum(v * v)
    mean = tl.sum(total) / hw
    var = tl.sum(total_sq) / hw - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)

    for start in range(0, hw, BLOCK_HW):
        offs = start + tl.arange(0, BLOCK_HW)
        mask = offs < hw
        v = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
        y = tl.minimum(tl.maximum(y, 0.0), 1.0)
        tl.store(out_ptr + c * hw + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        weight = self.batchnorm.weight
        bias = self.batchnorm.bias
        grid = (C,)
        _bn2d_clamp_kernel[grid](
            x, weight, bias, out,
            N, C, H, W, self.eps,
            BLOCK_HW=1024,
        )
        return out
