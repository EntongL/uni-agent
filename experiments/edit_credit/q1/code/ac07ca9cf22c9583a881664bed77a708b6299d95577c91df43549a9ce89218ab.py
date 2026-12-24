import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# GroupNorm mean / variance over each (batch, group) slice.
# x : (B, C, H, W) contiguous, channels within a group are contiguous so the
#     (C/H*W) slice for a given group is contiguous in memory.
# mean/var : (B, G)
# ----------------------------------------------------------------------------
@triton.jit
def _gn_stats_kernel(x_ptr, mean_ptr, var_ptr,
                     HW,
                     C, G,
                     BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    g = tl.program_id(1)

    base = x_ptr + (b * C + g * (C // G)) * HW
    count = (C // G) * HW

    sumv = tl.zeros((), dtype=tl.float32)
    sumsq = tl.zeros((), dtype=tl.float32)
    for off in tl.range(0, count, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < count
        v = tl.load(base + idx, mask=mask).to(tl.float32)
        sumv += tl.sum(v)
        sumsq += tl.sum(v * v)

    mean = sumv / count
    var = sumsq / count - mean * mean
    tl.store(mean_ptr + b * G + g, mean)
    tl.store(var_ptr + b * G + g, var)


# ----------------------------------------------------------------------------
# Elementwise: y = ((x - mean) * rstd) * gamma + beta, out = isnan(y).
# Because GroupNorm of a finite tensor is always finite, isnan(y) is False
# everywhere, but we still materialize the real normalized value and test it.
# ----------------------------------------------------------------------------
@triton.jit
def _gn_isnan_kernel(x_ptr, mean_ptr, var_ptr, gamma_ptr, beta_ptr, out_ptr,
                     HW,
                     C, G, eps,
                     BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    g = tl.program_id(1)
    cb = tl.program_id(2)  # block within the (C//G)*HW slice

    c_per_g = C // G
    base = x_ptr + (b * C + g * c_per_g) * HW
    count = c_per_g * HW

    mean = tl.load(mean_ptr + b * G + g)
    var = tl.load(var_ptr + b * G + g)
    rstd = 1.0 / tl.sqrt(var + eps)

    off = cb * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = off < count
    x = tl.load(base + off, mask=mask).to(tl.float32)

    # channel index within the whole C dimension
    c_idx = g * c_per_g + off // HW
    gamma = tl.load(gamma_ptr + c_idx, mask=mask).to(tl.float32)
    beta = tl.load(beta_ptr + c_idx, mask=mask).to(tl.float32)

    y = (x - mean) * rstd * gamma + beta
    # isnan via the IEEE property x != x (no tl.isnan in this Triton build)
    isnan = (y != y)
    tl.store(out_ptr + (b * C + c_idx) * HW + (off % HW), isnan, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = 1e-5
        self.register_buffer('weight', torch.ones(num_channels))
        self.register_buffer('bias', torch.zeros(num_channels))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        G = self.num_groups
        HW = H * W
        c_per_g = C // G
        eps = self.eps

        weight = self.weight.to(x.device)
        bias = self.bias.to(x.device)

        mean = torch.empty((B, G), device=x.device, dtype=torch.float32)
        var = torch.empty((B, G), device=x.device, dtype=torch.float32)

        _gn_stats_kernel[(B, G)](x, mean, var, HW, C, G, BLOCK_SIZE=1024)

        out = torch.empty((B, C, H, W), device=x.device, dtype=torch.bool)
        blocks = (c_per_g * HW + 1023) // 1024
        _gn_isnan_kernel[(B, G, blocks)](
            x, mean, var, weight, bias, out,
            HW, C, G, eps, BLOCK_SIZE=1024)

        return out
