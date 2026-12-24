import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _groupnorm_ge_kernel(
    Xp,           # raw float input (N, C, HW)
    Weightp,      # weight (C,)
    Biasp,        # bias (C,)
    Outp,         # output (N, C, HW)
    HW,
    threshold,
    eps,
    CHANNELS_PER_GROUP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // 32
    g = pid % 32

    count = CHANNELS_PER_GROUP * HW.to(tl.float32)
    gbase = n * 128 + g * CHANNELS_PER_GROUP

    s1 = tl.zeros((), dtype=tl.float32)
    s2 = tl.zeros((), dtype=tl.float32)

    for c in tl.range(0, CHANNELS_PER_GROUP):
        base = (gbase + c) * HW
        for off in tl.range(0, HW, BLOCK_SIZE):
            offs = off + tl.arange(0, BLOCK_SIZE)
            ptr = Xp + base + offs
            mask = offs < HW
            xf = tl.load(ptr, mask=mask).to(tl.float32)
            x = tl.where(xf >= threshold, 1.0, 0.0)
            s1 += tl.sum(x)
            s2 += tl.sum(x * x)

    mean = s1 / count
    var = s2 / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    for c in tl.range(0, CHANNELS_PER_GROUP):
        ch = g * CHANNELS_PER_GROUP + c
        base = (n * 128 + ch) * HW
        w = tl.load(Weightp + ch)
        b = tl.load(Biasp + ch)
        for off in tl.range(0, HW, BLOCK_SIZE):
            offs = off + tl.arange(0, BLOCK_SIZE)
            in_ptr = Xp + base + offs
            out_ptr = Outp + base + offs
            mask = offs < HW
            xf = tl.load(in_ptr, mask=mask).to(tl.float32)
            x = tl.where(xf >= threshold, 1.0, 0.0)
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
        N, C, H, W = x.shape
        HW = H * W
        groups = self._num_groups
        cpg = C // groups
        eps = self.gn.eps
        thr = float(self.threshold)

        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (N * groups,)

        _groupnorm_ge_kernel[grid](
            x, self.gn.weight, self.gn.bias, out,
            HW, thr, eps,
            CHANNELS_PER_GROUP=cpg, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
