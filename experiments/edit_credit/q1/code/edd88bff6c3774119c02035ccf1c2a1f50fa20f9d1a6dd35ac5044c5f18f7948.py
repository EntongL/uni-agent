import torch
import torch.nn as nn
import triton
import triton.language as tl


# x: (N, C, H, W), num_groups G, channels per group = C // G
# Each program handles one (n, g) pair: reduce over its channels*H*W elements.


@triton.jit
def _groupnorm_remainder_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    C, H, W, G, channels_per_group,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    g = tl.program_id(1)

    # element range for this group: channels [g*cpg, (g+1)*cpg) x H x W
    total = channels_per_group * H * W
    base = n * C * H * W + g * channels_per_group * H * W

    # first pass: sum and sum of squares
    _sum = tl.zeros((), dtype=tl.float32)
    _sumsq = tl.zeros((), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        # linear index within group -> (c, h, w)
        c = idx // (H * W)
        hw = idx % (H * W)
        addr = base + c * H * W + hw
        v = tl.load(x_ptr + addr, mask=mask, other=0.0).to(tl.float32)
        _sum += tl.sum(v)
        _sumsq += tl.sum(v * v)

    mean = _sum / total
    var = _sumsq / total - mean * mean
    rstd = tl.math.rsqrt(var + 1e-5)

    # second pass: normalize, apply weight/bias, remainder
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        c = idx // (H * W)
        hw = idx % (H * W)
        addr = base + c * H * W + hw
        v = tl.load(x_ptr + addr, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + g * channels_per_group + c, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(bias_ptr + g * channels_per_group + c, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
        # torch.remainder(y, 2.0) = y - 2.0 * floor(y / 2.0)
        result = y - 2.0 * tl.math.floor(y / 2.0)
        tl.store(out_ptr + addr, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.channels_per_group = num_channels // num_groups
        self.weight = torch.ones(num_channels)
        self.bias = torch.zeros(num_channels)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        G = self.num_groups
        cpg = self.channels_per_group
        BLOCK = 1024
        grid = (N, G)
        _groupnorm_remainder_kernel[grid](
            x, self.weight, self.bias, out,
            C, H, W, G, cpg,
            BLOCK=BLOCK,
        )
        return out
