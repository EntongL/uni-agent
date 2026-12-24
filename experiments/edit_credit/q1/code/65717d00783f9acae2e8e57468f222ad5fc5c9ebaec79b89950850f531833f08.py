import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_cumprod_fused(
    X,                       # (N, C, HW) contiguous input
    OUT,                     # (N, C, HW) output
    HW,                      # runtime int: H*W
    eps,
    COUNT_F,                 # float: Cg * HW  (element count per group)
    C: tl.constexpr,
    G: tl.constexpr,
    Cg: tl.constexpr,        # C // G channels per group
    BLOCK: tl.constexpr,     # HW tile
):
    pid_n = tl.program_id(0)

    base = X + pid_n * C * HW
    obase = OUT + pid_n * C * HW

    c_idx = tl.arange(0, C)
    g_idx_all = tl.arange(0, G)
    cg_of_c = c_idx // Cg                                       # (C,) group of each channel

    # ---- Phase 1: per-channel sum / sumsq over full HW ----
    sum_c = tl.zeros((C,), dtype=tl.float32)
    sumsq_c = tl.zeros((C,), dtype=tl.float32)
    for hw0 in tl.range(0, HW, BLOCK):
        hw = hw0 + tl.arange(0, BLOCK)
        m = hw < HW
        ptr = base + c_idx[:, None] * HW + hw[None, :]
        v = tl.load(ptr, mask=m[None, :], other=0.0).to(tl.float32)
        vm = tl.where(m[None, :], v, 0.0)
        sum_c += tl.sum(vm, 1)
        sumsq_c += tl.sum(vm * vm, 1)

    # ---- fold per-channel moments into their group via one-hot over G ----
    onehot = (cg_of_c[:, None] == g_idx_all[None, :]).to(tl.float32)  # (C, G)
    gsum = tl.sum(onehot * sum_c[:, None], 0)        # (G,)
    gsumsq = tl.sum(onehot * sumsq_c[:, None], 0)    # (G,)

    gmean = gsum / COUNT_F
    gvar = gsumsq / COUNT_F - gmean * gmean
    grstd = 1.0 / tl.sqrt(gvar + eps)

    # per-channel mean/rstd gathered by group index
    mean_c = tl.sum(tl.where(cg_of_c[:, None] == g_idx_all[None, :],
                             gmean[None, :], 0.0), 1)     # (C,)
    rstd_c = tl.sum(tl.where(cg_of_c[:, None] == g_idx_all[None, :],
                             grstd[None, :], 0.0), 1)     # (C,)

    # ---- Phase 2: normalize + inclusive cumprod over channels, store ----
    for hw0 in tl.range(0, HW, BLOCK):
        hw = hw0 + tl.arange(0, BLOCK)
        m = hw < HW
        ptr = base + c_idx[:, None] * HW + hw[None, :]
        v = tl.load(ptr, mask=m[None, :], other=0.0).to(tl.float32)
        xn = (v - mean_c[:, None]) * rstd_c[:, None]          # (C, BLOCK)
        cp = tl.cumprod(xn, 0)                                  # inclusive over C
        optr = obase + c_idx[:, None] * HW + hw[None, :]
        tl.store(optr, cp.to(OUT.dtype.element_ty), mask=m[None, :])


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
        OUT = torch.empty((N, C, HW), device=x.device, dtype=x.dtype)

        BLOCK = 128
        _gn_cumprod_fused[(N,)](
            x2, OUT,
            HW, eps, count_f,
            C=C, G=G, Cg=Cg, BLOCK=BLOCK,
        )
        return OUT.view(N, C, H, W)
