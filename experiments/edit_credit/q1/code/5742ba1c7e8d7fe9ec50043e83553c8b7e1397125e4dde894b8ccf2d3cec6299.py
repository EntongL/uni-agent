import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_isnan_kernel(
    x_ptr, out_ptr,
    num_channels, num_groups, height, width, eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, group) pair.
    b = tl.program_id(0)
    g = tl.program_id(1)

    channels_per_group = num_channels // num_groups
    c_start = g * channels_per_group
    c_end = c_start + channels_per_group

    # Compute mean and variance over the group's channels.
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for c in range(c_start, c_end):
        for h in range(0, height):
            for w in range(0, width):
                v = tl.load(x_ptr + b * num_channels * height * width
                            + c * height * width + h * width + w).to(tl.float32)
                total += v
                total_sq += v * v

    numel = channels_per_group * height * width
    mean = total / numel
    var = total_sq / numel - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Normalize and write isnan result.
    for c in range(c_start, c_end):
        for h in range(0, height):
            for w in range(0, width):
                v = tl.load(x_ptr + b * num_channels * height * width
                            + c * height * width + h * width + w).to(tl.float32)
                y = (v - mean) * rstd
                is_nan = tl.math.isnan(y)
                tl.store(out_ptr + b * num_channels * height * width
                         + c * height * width + h * width + w, is_nan)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        num_channels = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty_like(x)
        grid = (batch_size, self.num_groups)
        _groupnorm_isnan_kernel[grid](
            x, out,
            num_channels, self.num_groups, height, width, self.eps,
            BLOCK=64,
        )
        return out
