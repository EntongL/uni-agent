import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(
    x_ptr, mean_ptr, rstd_ptr,
    C, G, HW, cpg, eps,
    BLOCK: tl.constexpr,
):
    # one program per (b, g); reduce over cpg channels * HW spatial elems
    pid = tl.program_id(0)
    b = pid // G
    g = pid % G
    cpgHW = cpg * HW
    base = b * C * HW + (g * cpg) * HW
    offs = tl.arange(0, BLOCK)
    _s = tl.zeros((), dtype=torch.float32)
    _ss = tl.zeros((), dtype=torch.float32)
    for start in tl.range(0, cpgHW, BLOCK):
        e = start + offs
        # channel local = e // HW ; hw = e % HW
        # addr within group block is contiguous over [c, hw] with c major:
        # element e maps to c_local=e//HW, hw=e%HW, flat = c_local*HW + hw = e
        # because HW divides evenly, flat offset == e directly (c_local*HW+hw == e)
        ptr = x_ptr + base + e
        m = e < cpgHW
        v = tl.load(ptr, mask=m, other=0.0).to(tl.float32)
        _s += tl.sum(v)
        _ss += tl.sum(v * v)
    n = cpgHW
    mean = _s / n
    var = _ss / n - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(mean_ptr + pid, mean)
    tl.store(rstd_ptr + pid, rstd)


@triton.jit
def _gn_normcumprod_kernel(
    x_ptr, mean_ptr, rstd_ptr, w_ptr, b_ptr, out_ptr,
    C, G, H, W, HW, cpg,
    CP2: tl.constexpr,
):
    # one program per (b, hw); loop over C channels, normalize, cumprod over channel
    pid = tl.program_id(0)
    HWtot = HW
    hw = pid % HWtot
    b = pid // HWtot

    c_idx = tl.arange(0, CP2)
    cm = c_idx < C
    # group per channel: g_c = c * G // C
    g_c = (c_idx * G) // C
    # mean/rstd indexed by (b, g_c): stats pid was b*G+g
    stat_idx = b * G + g_c
    mean_c = tl.load(mean_ptr + stat_idx, mask=cm, other=0.0)
    rstd_c = tl.load(rstd_ptr + stat_idx, mask=cm, other=0.0)
    wc = tl.load(w_ptr + c_idx, mask=cm, other=0.0).to(tl.float32)
    bc = tl.load(b_ptr + c_idx, mask=cm, other=0.0).to(tl.float32)

    # x[b, c, hw] : addr = b*C*HW + c*HW + hw
    xaddr = x_ptr + b * C * HW + c_idx * HW + hw
    xv = tl.load(xaddr, mask=cm, other=0.0).to(tl.float32)
    normed = (xv - mean_c) * rstd_c * wc + bc
    normed = tl.where(cm, normed, 1.0)
    cp = tl.cumprod(normed, 0)
    optr = out_ptr + b * C * HW + c_idx * HW + hw
    tl.store(optr, cp, mask=cm)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels, eps=eps)
        self._C = num_channels
        self._G = num_groups
        self._eps = eps

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        G = self._G
        eps = self._eps
        HW = H * W
        cpg = C // G
        CP2 = max(1, triton.next_power_of_2(C))

        weight = self.group_norm.weight
        bias = self.group_norm.bias

        dev = x.device
        mean = torch.empty((B * G,), device=dev, dtype=torch.float32)
        rstd = torch.empty((B * G,), device=dev, dtype=torch.float32)
        out = torch.empty_like(x)

        cpgHW = cpg * HW
        BLOCK = 1024
        _gn_stats_kernel[(B * G,)](
            x, mean, rstd,
            C, G, HW, cpg, eps,
            BLOCK=BLOCK,
        )
        grid2 = (B * HW,)
        _gn_normcumprod_kernel[grid2](
            x, mean, rstd, weight, bias, out,
            C, G, H, W, HW, cpg,
            CP2=CP2,
        )
        return out
