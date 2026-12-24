import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_cumprod_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C, G, HW, eps,
    CPG,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)

    oc = tl.arange(0, BLOCK_C)
    ohw = tl.arange(0, BLOCK_HW)
    cmask = oc < C
    hwm = ohw < HW
    mask2 = cmask[:, None] & hwm[None, :]

    plane = C * HW
    base_in = x_ptr + pid_b * plane
    base_out = out_ptr + pid_b * plane

    if CPG == 1:
        # per-channel spatial normalization: reduce over HW for each channel c
        ptrs = base_in + oc[:, None] * HW + ohw[None, :]
        x = tl.load(ptrs, mask=mask2, other=0.0)
        nHW = HW.to(tl.float32)
        s = tl.sum(tl.where(hwm[None, :], x, 0.0), axis=1)
        mean = s / nHW
        xc = tl.where(mask2, x - mean[:, None], 0.0)
        var = tl.sum(xc * xc, axis=1) / nHW
        rstd = 1.0 / tl.sqrt(var + eps)
        w = tl.load(w_ptr + oc, mask=cmask, other=0.0)
        bb = tl.load(b_ptr + oc, mask=cmask, other=0.0)
        normed = (x * rstd[:, None] + (bb - mean * rstd)[:, None]) * w[:, None]
    else:
        # general group normalization: channel c group g=c//CPG spans CPG channels x HW
        # mean/var over group plane = CPG*HW. Compute per-channel then combine via group sums.
        ptrs = base_in + oc[:, None] * HW + ohw[None, :]
        x = tl.load(ptrs, mask=mask2, other=0.0)
        g_of_c = (oc // CPG)  # (BLOCK_C,)
        # build group id tensor; we need sum over channels in same group and over HW
        # channel-sum over HW first: chsum[c] = sum_hw x[c,hw]
        chsum = tl.sum(tl.where(hwm[None, :], x, 0.0), axis=1)  # (BLOCK_C,)
        chsq = tl.sum(tl.where(hwm[None, :], x * x, 0.0), axis=1)  # (BLOCK_C,)
        # scatter-add into groups: group_count = CPG channels
        BG = tl.cdiv(C, CPG)
        og = tl.arange(0, BG)
        # group sums via where over channels
        gm = (g_of_c[None, :] == og[:, None])  # (BG, BLOCK_C)
        gw_mask = gm & cmask[None, :]
        gsum_ch = tl.sum(tl.where(gw_mask, chsum[None, :], 0.0), axis=1)  # (BG,)
        gsum_sq = tl.sum(tl.where(gw_mask, chsq[None, :], 0.0), axis=1)  # (BG,)
        NG = (CPG * HW).to(tl.float32)
        gmean = gsum_ch / NG  # (BG,)
        gvar = gsum_sq / NG - gmean * gmean
        gvar = tl.maximum(gvar, 0.0)
        grstd = 1.0 / tl.sqrt(gvar + eps)
        # map each channel to its group stats
        mean_c = tl.sum(tl.where((g_of_c[None, :] == og[:, None]) & cmask[None, :], gmean[:, None], 0.0), axis=1)  # (BLOCK_C,)
        rstd_c = tl.sum(tl.where((g_of_c[None, :] == og[:, None]) & cmask[None, :], grstd[:, None], 0.0), axis=1)  # (BLOCK_C,)
        w = tl.load(w_ptr + oc, mask=cmask, other=0.0)
        bb = tl.load(b_ptr + oc, mask=cmask, other=0.0)
        normed = (x * rstd_c[:, None] + (bb - mean_c * rstd_c)[:, None]) * w[:, None]

    # padded channels -> multiplicative identity so cumprod over valid c is unaffected
    normed = tl.where(cmask[:, None], normed, 1.0)
    cp = tl.cumprod(normed, axis=0)  # cp[c, hw] = prod_{c'<=c} normed[c', hw]
    cp = tl.where(cmask[:, None], cp, 0.0)

    optrs = base_out + oc[:, None] * HW + ohw[None, :]
    tl.store(optrs, cp, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels, eps=eps)

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        CPG = C // self.num_groups
        gn = self.group_norm
        w = gn.weight
        bb = gn.bias
        x32 = x.contiguous()
        out = torch.empty_like(x32)
        # pick block sizes
        BLOCK_HW = max(triton.next_power_of_2(HW), 16)
        BLOCK_C = max(triton.next_power_of_2(C), 2)
        # guard tile size
        grid = (B,)
        _gn_cumprod_kernel[grid](
            x32, w, bb, out,
            B, C, self.num_groups, HW, self.eps,
            CPG,
            BLOCK_C=BLOCK_C,
            BLOCK_HW=BLOCK_HW,
        )
        return out
