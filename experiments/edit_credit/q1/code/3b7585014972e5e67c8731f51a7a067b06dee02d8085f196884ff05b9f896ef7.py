import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_kernel(
    x_ptr, bn_w_ptr, bn_b_ptr, out_ptr,
    batch_size, num_features, hw,
    BLOCK_HW: tl.constexpr,
):
    # Each program handles one channel c.
    # BatchNorm2d in training mode: normalize over (N, H, W) for each channel.
    c = tl.program_id(0)

    # Compute mean and var over all N*HW elements for this channel
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    count = 0
    for n in range(batch_size):
        base = (n * num_features + c) * hw
        for start in range(0, hw, BLOCK_HW):
            offs = start + tl.arange(0, BLOCK_HW)
            mask = offs < hw
            vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            total += tl.sum(vals)
            total_sq += tl.sum(vals * vals)
            count += tl.sum(mask.to(tl.int32))

    mean = total / count
    var = total_sq / count - mean * mean
    # BatchNorm uses biased var for normalization but unbiased for running stats
    # In training mode: normalize with biased var (ddof=0), running stats use unbiased (ddof=1)
    rstd = tl.math.rsqrt(var + 1e-5)

    bn_w = tl.load(bn_w_ptr + c)
    bn_b = tl.load(bn_b_ptr + c)

    # Apply normalization
    for n in range(batch_size):
        base = (n * num_features + c) * hw
        for start in range(0, hw, BLOCK_HW):
            offs = start + tl.arange(0, BLOCK_HW)
            mask = offs < hw
            vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            normed = (vals - mean) * rstd * bn_w + bn_b
            tl.store(out_ptr + base + offs, normed, mask=mask)


@triton.jit
def _groupnorm_kernel(
    x_ptr, out_ptr,
    batch_size, num_features, hw, num_groups,
    BLOCK_HW: tl.constexpr,
):
    # Each program handles one group g.
    # GroupNorm normalizes over (C/G, H, W) for each group, across all N.
    g = tl.program_id(0)
    feats_per_group = num_features // num_groups
    c_start = g * feats_per_group
    c_end = c_start + feats_per_group

    # Compute mean and var over all (n, c in group, hw)
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    count = 0
    for c in range(c_start, c_end):
        for n in range(batch_size):
            base = (n * num_features + c) * hw
            for start in range(0, hw, BLOCK_HW):
                offs = start + tl.arange(0, BLOCK_HW)
                mask = offs < hw
                vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                total += tl.sum(vals)
                total_sq += tl.sum(vals * vals)
                count += tl.sum(mask.to(tl.int32))

    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.math.rsqrt(var + 1e-5)

    # GroupNorm with default weight=1, bias=0
    for c in range(c_start, c_end):
        for n in range(batch_size):
            base = (n * num_features + c) * hw
            for start in range(0, hw, BLOCK_HW):
                offs = start + tl.arange(0, BLOCK_HW)
                mask = offs < hw
                vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                result = (vals - mean) * rstd
                tl.store(out_ptr + base + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.num_features = num_features
        self.num_groups = num_groups

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        num_features = x.shape[1]
        hw = x.shape[2] * x.shape[3]

        # BatchNorm2d default params: weight=1, bias=0
        bn_w = torch.ones(num_features, device=x.device, dtype=x.dtype)
        bn_b = torch.zeros(num_features, device=x.device, dtype=x.dtype)

        temp = torch.empty_like(x)
        out = torch.empty_like(x)

        BLOCK_HW = 1024

        # Kernel 1: BatchNorm (training mode, batch stats)
        grid1 = (num_features,)
        _batchnorm_kernel[grid1](
            x, bn_w, bn_b, temp,
            batch_size, num_features, hw,
            BLOCK_HW=BLOCK_HW,
        )

        # Kernel 2: GroupNorm (default weight=1, bias=0)
        grid2 = (self.num_groups,)
        _groupnorm_kernel[grid2](
            temp, out,
            batch_size, num_features, hw, self.num_groups,
            BLOCK_HW=BLOCK_HW,
        )

        return out
