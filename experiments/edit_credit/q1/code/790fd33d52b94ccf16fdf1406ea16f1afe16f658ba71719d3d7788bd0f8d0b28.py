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
    # total elements in this group: CPG * HW
    N = CPG * HW

    base = X + (b * C + 0) * (H * W)  # pointer to x[b, 0, 0, 0]
    # element (c, hw) linear offset from base: c*HW + hw

    s1 = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    s2 = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)

    total_vec = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)

    # We iterate over N elements. Map linear index i -> (c, hw): c = i // HW, hw = i % HW
    # offset = i  (since c*HW+hw == i)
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
    CBLOCK: tl.constexpr,
):
    pb = tl.program_id(0)
    phw = tl.program_id(1)
    b = pb
    hw = phw  # 0..HW-1, encodes (h, w): h = hw // W, w = hw % W

    # c index block
    c_offs = tl.arange(0, CBLOCK)
    cmask = c_offs < C

    # group for each channel: g(c) = c // CPG
    g_of_c = c_offs // CPG
    bg_idx = b * G + g_of_c  # per-channel (b,g) index into MEAN/RSTD

    mean_c = tl.load(MEAN + bg_idx, mask=cmask, other=0.0)
    rstd_c = tl.load(RSTD + bg_idx, mask=cmask, other=0.0)
    wt_c = tl.load(Wt + c_offs, mask=cmask, other=0.0)
    bs_c = tl.load(Bs + c_offs, mask=cmask, other=0.0)

    # x[b, c, hw] offset: (b*C + c)*HW + hw
    xptr = X + (b * C) * HW + hw
    # load vector over c: xptr + c_offs*HW
    xv = tl.load(xptr + c_offs * HW, mask=cmask, other=0.0).to(tl.float32)

    normed = (xv - mean_c) * rstd_c * wt_c.to(tl.float32) + bs_c.to(tl.float32)

    # cumprod over c (ascending). CBLOCK small power of two.
    # do inclusive scan via iterative prefix using log/exp? cumprod directly.
    # Since C small, use a manual loop-free approach with tl.cumprod.
    cp = tl.cumprod(normed, 0)
    # tl.cumprod gives inclusive cumprod over the axis.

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
        # reduce kernel grid: B*G programs
        _gn_reduce_kernel[(B * G,)](
            x, mean, rstd,
            B, C, H, W, G, CPG, HW,
            eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        # cumprod kernel grid: (B, HW)
        CBLOCK = 1
        while CBLOCK < C:
            CBLOCK *= 2
        _gn_cumprod_kernel[(B, HW)](
            x, mean, rstd, self.weight, self.bias, out,
            B, C, H, W, G, CPG, HW,
            CBLOCK=CBLOCK,
        )
        return out
