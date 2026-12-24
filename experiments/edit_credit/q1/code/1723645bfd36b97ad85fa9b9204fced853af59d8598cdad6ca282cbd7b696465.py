import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_clamp_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, C, HW, eps,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    total_elems = N * HW
    # Pass 1: sum
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, total_elems, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total_elems
        n = offs // HW
        i = offs % HW
        v = tl.load(x_ptr + n * (C * HW) + c * HW + i, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(v)
    mean = tl.sum(total) / total_elems
    # Pass 2: sum of squared deviations
    total_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, total_elems, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total_elems
        n = offs // HW
        i = offs % HW
        v = tl.load(x_ptr + n * (C * HW) + c * HW + i, mask=mask, other=0.0).to(tl.float32)
        d = v - mean
        total_sq += tl.sum(d * d)
    var = tl.sum(total_sq) / total_elems
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)

    for start in range(0, total_elems, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total_elems
        n = offs // HW
        i = offs % HW
        v = tl.load(x_ptr + n * (C * HW) + c * HW + i, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
        y = tl.minimum(tl.maximum(y, 0.0), 1.0)
        tl.store(out_ptr + n * (C * HW) + c * HW + i, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        _bn2d_clamp_kernel[(C,)](
            x,
            self.batchnorm.weight,
            self.batchnorm.bias,
            out,
            N, C, H * W, self.eps,
            BLOCK=1024,
        )
        return out
