import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_remainder_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    B, C, H, W, G, CPG,
    eps,
    SPATIAL,
    TILE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_g = tl.program_id(1)

    c0 = pid_g * CPG
    spatial_start = pid_b * C * SPATIAL + c0 * SPATIAL
    spatial_end = spatial_start + CPG * SPATIAL

    offs_s = spatial_start + tl.arange(0, TILE)
    mask_s = tl.arange(0, TILE) < (spatial_end - spatial_start)
    x = tl.load(x_ptr + offs_s, mask=mask_s, other=0.0)

    x = tl.where(mask_s, x, 0.0)
    count = CPG * SPATIAL
    mean = tl.sum(x, axis=0) / count
    xc = tl.where(mask_s, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / count
    rstd = 1.0 / tl.sqrt(var + eps)

    # channel index within the group for each element
    off = tl.arange(0, TILE)
    c_in_g = (off % (SPATIAL * CPG)) // SPATIAL
    ch = c0 + c_in_g

    w = tl.load(weight_ptr + ch, mask=mask_s, other=0.0)
    b = tl.load(bias_ptr + ch, mask=mask_s, other=0.0)

    y = xc * rstd * w + b
    # remainder(y, 2.0) = y - 2.0 * floor(y / 2.0), matching torch.remainder (sign of divisor)
    q = tl.floor(y / 2.0)
    y = y - 2.0 * q
    tl.store(out_ptr + offs_s, y, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        # Match nn.GroupNorm defaults: eps=1e-5, weight ~ N(0,1), bias = 0.
        self.eps = 1e-5
        self.weight = nn.Parameter(torch.randn(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        B, C, H, W = x.shape
        G = self.num_groups
        CPG = C // G
        SPATIAL = H * W
        out = torch.empty_like(x)

        TILE = max(16, triton.next_power_of_2(CPG * SPATIAL))
        grid = (B, G)
        _groupnorm_remainder_kernel[grid](
            x, self.weight, self.bias, out,
            B, C, H, W, G, CPG,
            self.eps,
            SPATIAL,
            TILE=TILE,
        )
        return out
