import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(
    XPtr,             # (N, C, HW) viewed
    GmeanPtr,         # (N, NG) out
    GrstdPtr,         # (N, NG) out
    N, C, HW, NG, G,  # ints
    eps,
    SBLK: tl.constexpr,
):
    n = tl.program_id(0)
    g = tl.program_id(1)

    # channels in this group: [g*G, g*G+G)
    base_c = g * G
    # accumulate sum and sumsq over G channels and HW spatial
    acc_sum = tl.zeros((SBLK,), dtype=torch.float32)
    acc_sq = tl.zeros((SBLK,), dtype=torch.float32)
    # We'll loop over channels and spatial blocks, accumulate scalars.
    s_sum = 0.0
    s_sq = 0.0
    c_off = tl.arange(0, SBLK)  # spatial block index helper (reused)
    for cc in tl.range(G):
        c = base_c + cc
        row_base = XPtr + n * C * HW + c * HW
        for s0 in tl.range(0, HW, SBLK):
            offs = s0 + c_off
            mask = offs < HW
            v = tl.load(row_base + offs, mask=mask, other=0.0).to(tl.float32)
            s_sum += tl.sum(v)
            s_sq += tl.sum(v * v)

    cnt = G * HW
    mean = s_sum / cnt
    var = s_sq / cnt - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    tl.store(GmeanPtr + n * NG + g, mean)
    tl.store(GrstdPtr + n * NG + g, rstd)


@triton.jit
def _gn_cumprod_kernel(
    XPtr,             # (N, C, HW)
    WPtr,             # (C,) weight
    BPtr,             # (C,) bias
    GmeanPtr,         # (N, NG)
    GrstdPtr,         # (N, NG)
    OPtr,             # (N, C, HW) out
    N, C, HW, NG, G,  # ints
    SBLK: tl.constexpr,
):
    n = tl.program_id(0)
    sb = tl.program_id(1)
    s0 = sb * SBLK
    offs = s0 + tl.arange(0, SBLK)
    mask = offs < HW

    row_base = XPtr + n * C * HW
    out_base = OPtr + n * C * HW

    rp = tl.ones((SBLK,), dtype=torch.float32)
    for c in tl.range(C):
        g = c // G
        m = tl.load(GmeanPtr + n * NG + g)
        r = tl.load(GrstdPtr + n * NG + g)
        w = tl.load(WPtr + c).to(tl.float32)
        b = tl.load(BPtr + c).to(tl.float32)
        xv = tl.load(row_base + c * HW + offs, mask=mask, other=0.0).to(tl.float32)
        norm = (xv - m) * r * w + b
        rp = rp * norm
        tl.store(out_base + c * HW + offs, rp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        NG = self.num_groups
        G = C // NG
        eps = self.eps

        dev = x.device
        gmean = torch.empty((N, NG), device=dev, dtype=torch.float32)
        grstd = torch.empty((N, NG), device=dev, dtype=torch.float32)
        out = torch.empty_like(x)

        SBLK = 128
        # stats kernel
        _gn_stats_kernel[(N, NG)](
            x, gmean, grstd,
            N, C, HW, NG, G, eps,
            SBLK=SBLK,
        )
        n_sblocks = triton.cdiv(HW, SBLK)
        _gn_cumprod_kernel[(N, n_sblocks)](
            x, self.weight, self.bias, gmean, grstd, out,
            N, C, HW, NG, G,
            SBLK=SBLK,
        )
        return out


def get_inputs():
    batch_size = 128
    num_channels = 3
    height, width = 32, 32
    x = torch.randn(batch_size, num_channels, height, width)
    return [x]


def get_init_inputs():
    num_channels = 3
    num_groups = 3
    eps = 1e-5
    return [num_channels, num_groups, eps]
