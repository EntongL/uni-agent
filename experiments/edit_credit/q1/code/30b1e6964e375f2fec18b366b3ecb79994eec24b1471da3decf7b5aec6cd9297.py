import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_addcmul_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    N, C, HW, eps,
    BLOCK: tl.constexpr,
):
    # x layout: (N, C, H, W) contiguous -> index = n*C*HW + c*HW + hw
    # BatchNorm2d: normalize over (N, HW) per channel c
    c = tl.program_id(0)
    total = N * HW
    # compute mean and var over all (n, hw) for this channel
    sum_val = tl.zeros((), dtype=tl.float32)
    sum_sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        # idx ranges over [0, N*HW), map to (n, hw)
        n = idx // HW
        hw = idx % HW
        addr = n * C * HW + c * HW + hw
        vals = tl.load(x_ptr + addr, mask=mask, other=0.0)
        sum_val += tl.sum(vals)
        sum_sq += tl.sum(vals * vals)
    mean = sum_val / total
    var = sum_sq / total - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    # normalize and apply addcmul: y = bn(x); out = y + y*y
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        n = idx // HW
        hw = idx % HW
        addr = n * C * HW + c * HW + hw
        vals = tl.load(x_ptr + addr, mask=mask, other=0.0)
        y = (vals - mean) * rstd * w + b
        out = y + y * y
        tl.store(out_ptr + addr, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        N, C, H, W = x.shape
        HW = H * W
        grid = (C,)
        _bn_addcmul_kernel[grid](
            x, y, self.batch_norm.weight, self.batch_norm.bias,
            N, C, HW, self.batch_norm.eps,
            BLOCK=4096,
        )
        return y
