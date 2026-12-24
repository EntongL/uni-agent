import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(
    Xp,           # input tensor  (N, C, HW)
    Weightp,      # weight        (C,)
    Biasp,        # bias          (C,)
    Outp,         # output        (N, C, HW)
    N, C, HW,
    GROUPS,
    eps,
    CHANNELS_PER_GROUP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // (GROUPS * CHANNELS_PER_GROUP)
    g = (pid // CHANNELS_PER_GROUP) % GROUPS
    ch = pid % CHANNELS_PER_GROUP

    base = (n * C + g * CHANNELS_PER_GROUP) * HW
    HWf = HW.to(tl.float32)

    mean = tl.zeros((), dtype=tl.float32)
    var = tl.zeros((), dtype=tl.float32)

    for k in tl.static_range(CHANNELS_PER_GROUP):
        c = g * CHANNELS_PER_GROUP + k
        for off in tl.range(0, HW, BLOCK_SIZE):
            offs = off + tl.arange(0, BLOCK_SIZE)
            ptr = Xp + base + k * HW + offs
            mask = offs < HW
            x = tl.load(ptr, mask=mask).to(tl.float32)
            mean += tl.sum(x)
            var += tl.sum(x * x)

    mean = mean / (CHANNELS_PER_GROUP * HWf)
    var = var / (CHANNELS_PER_GROUP * HWf)
    var = var - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(Weightp + ch)
    b = tl.load(Biasp + ch)

    ch_base = (n * C + ch) * HW
    for off in tl.range(0, HW, BLOCK_SIZE):
        offs = off + tl.arange(0, BLOCK_SIZE)
        in_ptr = Xp + ch_base + offs
        out_ptr = Outp + ch_base + offs
        mask = offs < HW
        x = tl.load(in_ptr, mask=mask).to(tl.float32)
        y = (x - mean) * rstd * w + b
        tl.store(out_ptr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, threshold, bias_shape):
        super().__init__()
        self.gn = nn.GroupNorm(num_groups, num_channels)
        self.threshold = threshold
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._num_groups = num_groups
        self._num_channels = num_channels

    def forward(self, x):
        x = torch.ge(x, self.threshold).to(torch.float32)
        N, C, H, W = x.shape
        HW = H * W
        groups = self._num_groups
        cpg = C // groups
        eps = self.gn.eps

        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (N * groups * cpg,)
        _groupnorm_kernel[grid](
            x, self.gn.weight, self.gn.bias, out,
            N, C, HW, groups, eps,
            CHANNELS_PER_GROUP=cpg,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
