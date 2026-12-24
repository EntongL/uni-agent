import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(
    X, Mean, Rstd,
    C, CPG, HW, eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)
    c0 = pid_g * CPG
    base = pid_n.to(tl.int64) * C * HW
    total = CPG * HW
    offs = tl.arange(0, BLOCK_SIZE)
    s1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    cnt = 0
    for start in tl.range(0, total, BLOCK_SIZE):
        i = start + offs
        mask = i < total
        c_local = i // HW
        hw = i - (i // HW) * HW
        addr = base + (c0 + c_local).to(tl.int64) * HW + hw
        v = tl.load(X + addr, mask=mask, other=0.0).to(tl.float32)
        s1 += v
        s2 += v * v
        cnt += tl.sum(tl.where(mask, 1.0, 0.0))
    n = cnt.to(tl.float32)
    mean = tl.sum(s1) / n
    var = tl.sum(s2) / n - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)
    goff = (pid_n * tl.num_programs(1) + pid_g)
    tl.store(Mean + goff, mean)
    tl.store(Rstd + goff, rstd)


@triton.jit
def _gn_apply_cumprod_kernel(
    X, Mean, Rstd, Wt, Bs, Out,
    C, CPG, HW,
):
    pid_n = tl.program_id(0)
    pid_hw = tl.program_id(1)
    base_in = pid_n.to(tl.int64) * C * HW + pid_hw
    base_out = pid_n.to(tl.int64) * C * HW + pid_hw
    ngroups = C // CPG
    mbase = pid_n * ngroups
    acc = 1.0
    for c in tl.range(0, C):
        g = c // CPG
        xval = tl.load(X + base_in + c.to(tl.int64) * HW).to(tl.float32)
        m = tl.load(Mean + mbase + g)
        r = tl.load(Rstd + mbase + g)
        w = tl.load(Wt + c).to(tl.float32)
        b = tl.load(Bs + c).to(tl.float32)
        y = (xval - m) * r * w + b
        acc = acc * y
        tl.store(Out + base_out + c.to(tl.int64) * HW, acc.to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels, eps=eps)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, Wd = x.shape
        HW = H * Wd
        G = self.num_groups
        CPG = C // G
        eps = self.eps
        dev = x.device
        weight = self.group_norm.weight
        bias = self.group_norm.bias

        Mean = torch.empty((B * G,), device=dev, dtype=torch.float32)
        Rstd = torch.empty((B * G,), device=dev, dtype=torch.float32)
        out = torch.empty_like(x)

        BLOCK_SIZE = 128
        _gn_stats_kernel[(B, G)](
            x, Mean, Rstd, C, CPG, HW, eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        _gn_apply_cumprod_kernel[(B, HW)](
            x, Mean, Rstd, weight, bias, out,
            C, CPG, HW,
        )
        return out
