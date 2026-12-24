import math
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
    s = tl.sum(tl.zeros((BLOCK,), dtype=tl.float32))
    ss = tl.sum(tl.zeros((BLOCK,), dtype=tl.float32))
    for start in tl.range(0, cpgHW, BLOCK):
        e = start + offs
        ptr = x_ptr + base + e
        m = e < cpgHW
        v = tl.load(ptr, mask=m, other=0.0).to(tl.float32)
        s += tl.sum(v)
        ss += tl.sum(v * v)
    n = cpgHW
    mean = s / n
    var = ss / n - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(mean_ptr + pid, mean)
    tl.store(rstd_ptr + pid, rstd)


@triton.jit
def _gn_normcumprod_kernel(
    x_ptr, mean_ptr, rstd_ptr, w_ptr, b_ptr, out_ptr,
    C, G, HW, cpg,
    CP2: tl.constexpr, BHW: tl.constexpr,
):
    # program handles one b and a tile of BHW consecutive hw positions; 2D tile [CP2, BHW]
    pid = tl.program_id(0)
    NBLK = tl.cdiv(HW, BHW)
    b = pid // NBLK
    blk = pid % NBLK
    hw0 = blk * BHW

    c_idx = tl.arange(0, CP2)
    hw_idx = hw0 + tl.arange(0, BHW)
    cm = c_idx < C
    hwm = (hw_idx < HW)
    mask2 = cm[:, None] & hwm[None, :]

    g_c = (c_idx * G) // C
    stat_idx = b * G + g_c
    mean_c = tl.load(mean_ptr + stat_idx, mask=cm, other=0.0)
    rstd_c = tl.load(rstd_ptr + stat_idx, mask=cm, other=0.0)
    wc = tl.load(w_ptr + c_idx, mask=cm, other=0.0).to(tl.float32)
    bc = tl.load(b_ptr + c_idx, mask=cm, other=0.0).to(tl.float32)

    addr = x_ptr + b * C * HW + c_idx[:, None] * HW + hw_idx[None, :]
    xv = tl.load(addr, mask=mask2, other=0.0).to(tl.float32)
    mb = tl.broadcast_to(mean_c[:, None], (CP2, BHW))
    rb = tl.broadcast_to(rstd_c[:, None], (CP2, BHW))
    wb = tl.broadcast_to(wc[:, None], (CP2, BHW))
    bb = tl.broadcast_to(bc[:, None], (CP2, BHW))
    normed = (xv - mb) * rb * wb + bb
    normed = tl.where(mask2, normed, 1.0)
    cp = tl.cumprod(normed, 0)
    optr = out_ptr + b * C * HW + c_idx[:, None] * HW + hw_idx[None, :]
    tl.store(optr, cp, mask=mask2)


def _choose_bhw(B, HW, cap):
    hp2 = max(1, triton.next_power_of_2(HW))
    bhw = 1
    # grow bhw (pow2) until total programs B*cdiv(HW,bhw) <= cap
    while bhw < hp2 and B * math.ceil(HW / bhw) > cap:
        bhw = bhw * 2
    if B * math.ceil(HW / bhw) > cap:
        # even full hp2 too many programs; fold extra b into a loop by capping grid and looping b
        bhw = hp2
    return bhw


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

        BLOCK = 1024
        _gn_stats_kernel[(B * G,)](
            x, mean, rstd,
            C, G, HW, cpg, eps,
            BLOCK=BLOCK,
        )

        BHW = _choose_bhw(B, HW, 65535)
        NBLK = math.ceil(HW / BHW)
        _gn_normcumprod_kernel[(B * NBLK,)](
            x, mean, rstd, weight, bias, out,
            C, G, HW, cpg,
            CP2=CP2, BHW=BHW,
        )
        return out
