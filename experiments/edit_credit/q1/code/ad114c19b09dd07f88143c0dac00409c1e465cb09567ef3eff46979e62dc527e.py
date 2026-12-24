import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_reduce_kernel(
    X, MEAN, RSTD,
    B, C, H, W, G, CPG, HW,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid_bg = tl.program_id(0)
    b = pid_bg // G
    g = pid_bg % G

    c0 = g * CPG
    N = CPG * HW

    base = X + (b * C + 0) * (H * W)

    s1 = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    s2 = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)

    for start in tl.range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        val = tl.load(base + offs, mask=mask)
        vf = val.to(tl.float32)
        s1 += vf
        s2 += vf * vf

    s1_sum = tl.sum(s1)
    s2_sum = tl.sum(s2)
    mean = s1_sum / N
    var = s2_sum / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    tl.store(MEAN + pid_bg, mean)
    tl.store(RSTD + pid_bg, rstd)


@triton.jit
def _gn_cumprod_kernel(
    X, MEAN, RSTD, Wt, Bs, OUT,
    B, C, H, W, G, CPG, HW,
    N_ITEM,
    CBLOCK: tl.constexpr,
    ITERS: tl.constexpr,
):
    pid = tl.program_id(0)

    c_offs = tl.arange(0, CBLOCK)
    cmask = c_offs < C
    g_of_c = c_offs // CPG
    wt_c = tl.load(Wt + c_offs, mask=cmask, other=0.0).to(tl.float32)
    bs_c = tl.load(Bs + c_offs, mask=cmask, other=0.0).to(tl.float32)

    # each program handles ITERS consecutive item indices starting at pid*ITERS
    # item index t in [0, N_ITEM) maps to b = t // HW, hw = t % HW
    base_t = pid * ITERS
    for it in tl.range(ITERS):
        t = base_t + it
        if t < N_ITEM:
            b = t // HW
            hw = t % HW
            bg_idx = b * G + g_of_c
            mean_c = tl.load(MEAN + bg_idx, mask=cmask, other=0.0)
            rstd_c = tl.load(RSTD + bg_idx, mask=cmask, other=0.0)

            xptr = X + (b * C) * HW + hw
            xv = tl.load(xptr + c_offs * HW, mask=cmask, other=0.0).to(tl.float32)

            normed = (xv - mean_c) * rstd_c * wt_c + bs_c
            cp = tl.cumprod(normed, 0)

            outptr = OUT + (b * C) * HW + hw
            tl.store(outptr + c_offs * HW, cp.to(OUT.dtype.element_ty), mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        B, C, H, W = x.shape
        G = self.num_groups
        CPG = C // G
        HW = H * W
        eps = self.eps

        x = x.contiguous()
        dev = x.device

        mean = torch.empty((B * G,), device=dev, dtype=torch.float32)
        rstd = torch.empty((B * G,), device=dev, dtype=torch.float32)
        out = torch.empty_like(x)

        N = CPG * HW
        BLOCK_SIZE = 1024
        _gn_reduce_kernel[(B * G,)](
            x, mean, rstd,
            B, C, H, W, G, CPG, HW,
            eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        CBLOCK = 1
        while CBLOCK < C:
            CBLOCK *= 2

        N_ITEM = B * HW
        # choose program count so that grid <= 65535 and ITERS integer-ish
        max_progs = 65535
        nprog = min(max_progs, N_ITEM)
        # round nprog down to a divisor-ish; just compute ITERS = ceil
        ITERS = (N_ITEM + nprog - 1) // nprog
        nprog = (N_ITEM + ITERS - 1) // ITERS
        # nprog must be <= 65535; it is since ITERS>=1
        _gn_cumprod_kernel[(nprog,)](
            x, mean, rstd, self.weight, self.bias, out,
            B, C, H, W, G, CPG, HW,
            N_ITEM,
            CBLOCK=CBLOCK,
            ITERS=ITERS,
        )
        return out
