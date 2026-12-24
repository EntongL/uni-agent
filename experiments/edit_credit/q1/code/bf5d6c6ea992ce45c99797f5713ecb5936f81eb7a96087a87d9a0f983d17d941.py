import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_two(x):
    # fmodf(x, 2.0) = x - 2.0 * trunc(x / 2.0), computed as a pure-float
    # reduction (no int conversion) so it lands in [0, 2).
    r = x
    for _ in tl.static_range(40):
        q = r / 2.0
        r = r - q * 2.0
    return r


@triton.jit
def _groupnorm_remainder_kernel(
    X, Y, GWeight, GBias,
    N, C, H, Wd, G,
    TILE: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)

    channels_per_group = C // G
    start_c = pid_g * channels_per_group
    total = C * H * Wd
    inv_total = 1.0 / total
    eps = 1e-5

    mean = tl.zeros((TILE,), dtype=tl.float32)
    var = tl.zeros((TILE,), dtype=tl.float32)

    for i in tl.range(0, total, TILE):
        offs = start_c * H * Wd + i + tl.arange(0, TILE)
        vals = tl.load(X + pid_n * total + offs, mask=offs < total, other=0.0)
        mean += tl.sum(vals)
        var += tl.sum(vals * vals)

    mean = mean * inv_total
    var = var * inv_total - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    for i in tl.range(0, total, TILE):
        offs = start_c * H * Wd + i + tl.arange(0, TILE)
        mask = offs < total
        vals = tl.load(X + pid_n * total + offs, mask=mask, other=0.0)
        c = (i + tl.arange(0, TILE)) // (H * Wd)
        w = tl.load(GWeight + start_c + c, mask=mask, other=0.0)
        b = tl.load(GBias + start_c + c, mask=mask, other=0.0)
        y = (vals - mean) * rstd * w + b
        r = _fmod_two(y)
        tl.store(Y + pid_n * total + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, Wd = x.shape
        G = self.num_groups
        y = torch.empty_like(x)
        TILE = 256
        grid = (N, G)
        _groupnorm_remainder_kernel[grid](
            x, y, self.weight, self.bias,
            N, C, H, Wd, G,
            TILE=TILE,
        )
        return y
