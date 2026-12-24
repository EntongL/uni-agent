import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _meanvar_kernel(
    Xp,           # raw float input (N, C, HW)
    Mv,           # mean/var scratch (N, GROUPS, 2)
    HW,
    threshold,
    eps,
    CHANNELS_PER_GROUP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // 32
    g = pid % 32

    HWf = HW.to(tl.float32)
    count = CHANNELS_PER_GROUP * HWf

    s1 = tl.zeros((), dtype=tl.float32)
    s2 = tl.zeros((), dtype=tl.float32)

    for c in tl.range(0, CHANNELS_PER_GROUP):
        base = ((n * 128) + (g * CHANNELS_PER_GROUP + c)) * HW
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

    mptr = Mv + pid * 2
    tl.store(mptr, mean)
    tl.store(mptr + 1, rstd)


@triton.jit
def _apply_kernel(
    Xp,           # raw float input (N, C, HW)
    Weightp,      # weight (C,)
    Biasp,        # bias (C,)
    Mv,           # mean/var scratch (N, GROUPS, 2)
    Outp,         # output (N, C, HW)
    HW,
    threshold,
    CHANNELS_PER_GROUP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // (32 * CHANNELS_PER_GROUP)
    g = (pid // CHANNELS_PER_GROUP) % 32
    ch = pid % CHANNELS_PER_GROUP

    mean = tl.load(Mv + (n * 32 + g) * 2)
    rstd = tl.load(Mv + (n * 32 + g) * 2 + 1)
    w = tl.load(Weightp + ch)
    b = tl.load(Biasp + ch)

    base = (n * 128 + ch) * HW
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
        mv = torch.empty(N, groups, 2, device=x.device, dtype=torch.float32)
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024

        _meanvar_kernel[(N * groups,)](
            x, mv, HW, thr, eps,
            CHANNELS_PER_GROUP=cpg, BLOCK_SIZE=BLOCK_SIZE,
        )
        _apply_kernel[(N * groups * cpg,)](
            x, self.gn.weight, self.gn.bias, mv, out, HW, thr,
            CHANNELS_PER_GROUP=cpg, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
