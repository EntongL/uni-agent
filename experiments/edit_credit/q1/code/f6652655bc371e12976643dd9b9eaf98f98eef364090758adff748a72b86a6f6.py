import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x_ptr, sum_ptr, sum_sq_ptr,
    batch, num_features, height, width,
    BLOCK: tl.constexpr,
):
    # Grid: (num_features, batch)
    c = tl.program_id(0)
    b = tl.program_id(1)
    hw = height * width
    base = (b * num_features + c) * hw

    _sum = tl.zeros([BLOCK], dtype=tl.float32)
    _sum_sq = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, hw, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < hw
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        _sum += vals
        _sum_sq += vals * vals

    tl.atomic_add(sum_ptr + c, tl.sum(_sum))
    tl.atomic_add(sum_sq_ptr + c, tl.sum(_sum_sq))


@triton.jit
def _bn_gelu_apply_kernel(
    x_ptr, weight_ptr, bias_ptr, sum_ptr, sum_sq_ptr, out_ptr,
    batch, num_features, height, width, eps,
    BLOCK: tl.constexpr,
):
    # Grid: (num_features, batch)
    c = tl.program_id(0)
    b = tl.program_id(1)
    hw = height * width
    total = batch * hw
    base = (b * num_features + c) * hw

    total_sum = tl.load(sum_ptr + c)
    total_sum_sq = tl.load(sum_sq_ptr + c)
    mean = total_sum / total
    var = total_sum_sq / total - mean * mean
    inv_std = 1.0 / tl.sqrt(var + eps)

    w_c = tl.load(weight_ptr + c).to(tl.float32)
    b_c = tl.load(bias_ptr + c).to(tl.float32)

    for start in range(0, hw, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < hw
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        normalized = (vals - mean) * inv_std * w_c + b_c
        gelu = 0.5 * normalized * (1.0 + tl.math.erf(normalized * 0.7071067811865476))
        tl.store(out_ptr + base + offs, gelu.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_features, eps, momentum):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features=num_features, eps=eps, momentum=momentum)
        self.gelu = nn.GELU()
        self.eps = eps

    def forward(self, x):
        out = torch.empty_like(x)
        batch, num_features, height, width = x.shape
        weight = self.bn.weight
        bias = self.bn.bias

        # Allocate stats buffer
        sum_buf = torch.zeros(num_features, device=x.device, dtype=torch.float32)
        sum_sq_buf = torch.zeros(num_features, device=x.device, dtype=torch.float32)

        # Kernel 1: compute stats
        grid1 = (num_features, batch)
        _bn_stats_kernel[grid1](
            x, sum_buf, sum_sq_buf,
            batch, num_features, height, width,
            BLOCK=1024,
        )

        # Kernel 2: apply normalization and GELU
        grid2 = (num_features, batch)
        _bn_gelu_apply_kernel[grid2](
            x, weight, bias, sum_buf, sum_sq_buf, out,
            batch, num_features, height, width, self.eps,
            BLOCK=1024,
        )

        return out
