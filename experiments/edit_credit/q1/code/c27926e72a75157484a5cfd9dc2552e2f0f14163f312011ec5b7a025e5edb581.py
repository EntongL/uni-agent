import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn3d_hardtanh_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr,
    out_ptr,
    N, C, D, H, W,
    eps,
    hardtanh_min, hardtanh_max,
    BLOCK: tl.constexpr,
):
    # Each program handles one (n, c) slice, looping over the D*H*W spatial dims.
    n = tl.program_id(0)
    c = tl.program_id(1)

    spatial = D * H * W
    base = (n * C + c) * spatial

    # Compute mean and variance over the spatial dims for this (n, c).
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    count = 0
    for off in range(0, spatial, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < spatial
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
        count += tl.sum(mask.to(tl.float32))

    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)

    for off in range(0, spatial, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < spatial
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (vals - mean) * rstd * w + b
        y = tl.minimum(tl.maximum(y, hardtanh_min), hardtanh_max)
        tl.store(out_ptr + base + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, hardtanh_min, hardtanh_max):
        super().__init__()
        self.batch_norm3d = nn.BatchNorm3d(num_features, eps=eps, momentum=momentum)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)
        self.eps = eps
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max

    def forward(self, x):
        x = x.contiguous()
        N, C, D, H, W = x.shape
        out = torch.empty_like(x)
        grid = (N, C)
        _bn3d_hardtanh_kernel[grid](
            x,
            self.batch_norm3d.weight,
            self.batch_norm3d.bias,
            self.batch_norm3d.running_mean,
            self.batch_norm3d.running_var,
            out,
            N, C, D, H, W,
            self.eps,
            self.hardtanh_min,
            self.hardtanh_max,
            BLOCK=1024,
        )
        return out
