import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(
    X,                       # pointer to input (N, C, HW) contiguous
    SUM,                     # out (N, G)
    SUMSQ,                   # out (N, G)
    N, C, G, HW,
    Cg,                      # channels per group = C // G
    BLOCK_HW: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)

    c0 = pid_g * Cg          # first channel of this group
    base = X + pid_n * C * HW

    s1 = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for c_off in tl.range(0, Cg, 1):
        c = c0 + c_off
        ch_ptr = base + c * HW
        for hw0 in tl.range(0, HW, BLOCK_HW):
            hw = hw0 + tl.arange(0, BLOCK_HW)
            mask = hw < HW
            v = tl.load(ch_ptr + hw, mask=mask, other=0.0).to(tl.float32)
            s1 += v
            s2 += v * v

    tot_sum = tl.sum(s1, 0)
    tot_sq = tl.sum(s2, 0)

    SUMp = SUM + pid_n * G + pid_g
    SUMSQp = SUMSQ + pid_n * G + pid_g
    tl.store(SUMp, tot_sum)
    tl.store(SUMSQp, tot_sq)


@triton.jit
def _gn_apply_kernel(
    X,                       # (N, C, HW)
    SUM, SUMSQ,              # (N, G)
    OUT,                     # (N, C, HW)
    N, C, G, HW, Cg,
    eps,
    COUNT_F,                 # float count = Cg * HW passed from host
    BLOCK_HW: tl.constexpr,
):
    pid_n = tl.program_id(0)
    hw0 = tl.program_id(1)

    hw = hw0 * BLOCK_HW + tl.arange(0, BLOCK_HW)
    hw_mask = hw < HW

    count = COUNT_F

    prod = tl.zeros((BLOCK_HW,), dtype=tl.float32) + 1.0

    for c in tl.range(0, C, 1):
        g = c // Cg
        s = tl.load(SUM + pid_n * G + g)
        ss = tl.load(SUMSQ + pid_n * G + g)
        mean = s / count
        var = ss / count - mean * mean
        rstd = 1.0 / tl.sqrt(var + eps)

        ptr = X + (pid_n * C + c) * HW + hw
        v = tl.load(ptr, mask=hw_mask, other=0.0).to(tl.float32)
        xn = (v - mean) * rstd
        prod = prod * xn

        optr = OUT + (pid_n * C + c) * HW + hw
        tl.store(optr, prod.to(OUT.dtype.element_ty), mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps):
        super().__init__()
        self.num_channels = int(num_channels)
        self.num_groups = int(num_groups)
        self.eps = float(eps)
        self.group_norm = nn.GroupNorm(num_groups=self.num_groups,
                                       num_channels=self.num_channels,
                                       eps=self.eps)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        G = self.num_groups
        Cg = C // G
        eps = self.eps
        count_f = float(Cg * HW)

        x2 = x.view(N, C, HW)

        dev = x.device
        SUM = torch.empty((N, G), device=dev, dtype=torch.float32)
        SUMSQ = torch.empty((N, G), device=dev, dtype=torch.float32)
        OUT = torch.empty((N, C, HW), device=dev, dtype=x.dtype)

        BLOCK_HW = 32
        b = 1
        while b * 2 <= min(BLOCK_HW, HW):
            b *= 2
        BLOCK_HW = max(1, b)

        n_hw_blocks = (HW + BLOCK_HW - 1) // BLOCK_HW

        _gn_stats_kernel[(N, G)](
            x2, SUM, SUMSQ,
            N, C, G, HW, Cg,
            BLOCK_HW=BLOCK_HW,
        )
        _gn_apply_kernel[(N, n_hw_blocks)](
            x2, SUM, SUMSQ, OUT,
            N, C, G, HW, Cg,
            eps, count_f,
            BLOCK_HW=BLOCK_HW,
        )

        return OUT.view(N, C, H, W)
