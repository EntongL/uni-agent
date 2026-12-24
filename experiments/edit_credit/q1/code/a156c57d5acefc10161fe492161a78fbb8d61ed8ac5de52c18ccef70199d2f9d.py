import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_normalize_kernel(
    X, W, B, Y,
    N, C, HW, G, CPG,
    eps,
    HW_BLOCK: tl.constexpr,
    CPG_C: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // G
    g = pid % G

    c_start = g * CPG
    count = CPG * HW

    # ---- pass 1: sum and sumsq over group (channels in group * HW) ----
    total_sum = 0.0
    total_sq = 0.0
    for ci in tl.static_range(CPG_C):
        c = c_start + ci
        base = X + ((n * C + c) * HW)
        for h0 in tl.range(0, HW, HW_BLOCK):
            offs = h0 + tl.arange(0, HW_BLOCK)
            m = offs < HW
            v = tl.load(base + offs, mask=m).to(tl.float32)
            total_sum += tl.sum(v)
            total_sq += tl.sum(v * v)

    mean = total_sum / count
    var = total_sq / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- pass 2: normalize each channel in group, store to Y ----
    for ci in tl.static_range(CPG_C):
        c = c_start + ci
        wv = tl.load(W + c).to(tl.float32)
        bv = tl.load(B + c).to(tl.float32)
        base = X + ((n * C + c) * HW)
        ybase = Y + ((n * C + c) * HW)
        for h0 in tl.range(0, HW, HW_BLOCK):
            offs = h0 + tl.arange(0, HW_BLOCK)
            m = offs < HW
            v = tl.load(base + offs, mask=m).to(tl.float32)
            nv = (v - mean) * rstd * wv + bv
            tl.store(ybase + offs, nv.to(Y.dtype.element_ty), mask=m)


@triton.jit
def _cumprod_c3_kernel(
    Y, OUT,
    HW,
    HW_BLOCK: tl.constexpr,
):
    # C == 3 fixed path; each program handles one (n, hw_tile)
    n = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs = pid_h * HW_BLOCK + tl.arange(0, HW_BLOCK)
    m = offs < HW

    y0 = tl.load(Y + ((n * 3 + 0) * HW) + offs, mask=m).to(tl.float32)
    y1 = tl.load(Y + ((n * 3 + 1) * HW) + offs, mask=m).to(tl.float32)
    y2 = tl.load(Y + ((n * 3 + 2) * HW) + offs, mask=m).to(tl.float32)

    o0 = y0
    o1 = y0 * y1
    o2 = o1 * y2

    obase = OUT + (n * 3 * HW)
    tl.store(obase + (0 * HW) + offs, o0.to(OUT.dtype.element_ty), mask=m)
    tl.store(obase + (1 * HW) + offs, o1.to(OUT.dtype.element_ty), mask=m)
    tl.store(obase + (2 * HW) + offs, o2.to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _generic_cumprod(
    Y, OUT,
    C, HW,
):
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs = pid_h * 128 + tl.arange(0, 128)
    m = offs < HW
    acc = tl.full((128,), 1.0, dtype=tl.float32)
    for c in tl.range(0, C):
        yv = tl.load(Y + ((pid_n * C + c) * HW) + offs, mask=m).to(tl.float32)
        acc = acc * yv
        tl.store(OUT + ((pid_n * C + c) * HW) + offs, acc.to(OUT.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels, eps=eps)
        self._num_channels = num_channels
        self._num_groups = num_groups
        self._eps = eps

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        G = self._num_groups
        CPG = C // G
        eps = self._eps
        w = self.group_norm.weight
        b = self.group_norm.bias

        y = torch.empty_like(x)
        out = torch.empty_like(x)

        HW_BLOCK = max(16, min(triton.next_power_of_2(HW), 1024))

        grid1 = (N * G,)
        _gn_normalize_kernel[grid1](
            x, w, b, y,
            N, C, HW, G, CPG,
            eps,
            HW_BLOCK=HW_BLOCK,
            CPG_C=CPG,
        )

        if C == 3:
            HB = 256
            n_hblocks = triton.cdiv(HW, HB)
            _cumprod_c3_kernel[(N, n_hblocks)](
                y, out,
                HW,
                HW_BLOCK=HB,
            )
        else:
            _generic_cumprod[(N, triton.cdiv(HW, 128))](
                y, out, C, HW,
            )

        return out
