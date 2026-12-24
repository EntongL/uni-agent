import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_cumprod_fused(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C, G, H, W, HW, cpg, eps,
    CP2: tl.constexpr, GP2: tl.constexpr, BTILE: tl.constexpr,
):
    b = tl.program_id(0)
    c_idx = tl.arange(0, CP2)
    cm = c_idx < C
    g_c = (c_idx * G) // C
    # group-equivalence matrix M[c,c'] = 1 if same group
    Mc = (g_c[:, None] == g_c[None, :]) & (cm[:, None] & cm[None, :])
    Mcf = Mc.to(tl.float32)

    hoffs = tl.arange(0, BTILE)
    base = b * C * HW
    # ---- phase 1: per-channel sum / sumsq over HW ----
    sc = tl.zeros((CP2,), dtype=tl.float32)
    ssc = tl.zeros((CP2,), dtype=tl.float32)
    for h0 in tl.range(0, HW, BTILE):
        ht = h0 + hoffs
        hm = ht < HW
        m2 = cm[:, None] & hm[None, :]
        addr = x_ptr + base + c_idx[:, None] * HW + ht[None, :]
        v = tl.load(addr, mask=m2, other=0.0).to(tl.float32)
        vr = tl.sum(v, axis=1)
        v2 = v * v
        v2r = tl.sum(v2, axis=1)
        sc += vr
        ssc += v2r
    # ---- group stats broadcast back to per-channel ----
    # S_group[c] = sum_{c'} M[c,c'] * sc[c']
    scb = tl.broadcast_to(sc[None, :], (CP2, CP2))
    sgb = tl.sum(Mcf * scb, axis=1)
    sscb = tl.broadcast_to(ssc[None, :], (CP2, CP2))
    ssgb = tl.sum(Mcf * sscb, axis=1)
    cnt = cpg * HW
    mean_c = sgb / cnt
    var_c = ssgb / cnt - mean_c * mean_c
    rstd_c = 1.0 / tl.sqrt(var_c + eps)
    wc = tl.load(w_ptr + c_idx, mask=cm, other=0.0).to(tl.float32)
    bc = tl.load(b_ptr + c_idx, mask=cm, other=0.0).to(tl.float32)

    # ---- phase 2: normalize tile + inclusive cumprod over channel (axis 0) ----
    for h0 in tl.range(0, HW, BTILE):
        ht = h0 + hoffs
        hm = ht < HW
        m2 = cm[:, None] & hm[None, :]
        addr = x_ptr + base + c_idx[:, None] * HW + ht[None, :]
        v = tl.load(addr, mask=m2, other=0.0).to(tl.float32)
        mb = tl.broadcast_to(mean_c[:, None], (CP2, BTILE))
        rb = tl.broadcast_to(rstd_c[:, None], (CP2, BTILE))
        wb = tl.broadcast_to(wc[:, None], (CP2, BTILE))
        bb = tl.broadcast_to(bc[:, None], (CP2, BTILE))
        normed = (v - mb) * rb * wb + bb
        normed = tl.where(m2, normed, 1.0)
        cp = tl.cumprod(normed, 0)
        optr = out_ptr + base + c_idx[:, None] * HW + ht[None, :]
        tl.store(optr, cp, mask=m2)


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
        CP2 = triton.next_power_of_2(C)
        GP2 = triton.next_power_of_2(G)
        BTILE = 128
        if HW < BTILE:
            BTILE = triton.next_power_of_2(HW)

        weight = self.group_norm.weight
        bias = self.group_norm.bias
        dev = x.device
        out = torch.empty_like(x)

        _gn_cumprod_fused[(B,)](
            x, weight, bias, out,
            C, G, H, W, HW, cpg, eps,
            CP2=CP2, GP2=GP2, BTILE=BTILE,
        )
        return out
