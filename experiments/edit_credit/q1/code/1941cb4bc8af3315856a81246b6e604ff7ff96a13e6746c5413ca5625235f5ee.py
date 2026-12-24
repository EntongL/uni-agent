import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_cumprod_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C, G, HW, eps, CPG, BG,
    IS_CPG1: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
    BLOCK_G: tl.constexpr,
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

    ptrs = base_in + oc[:, None] * HW + ohw[None, :]
    x = tl.load(ptrs, mask=mask2, other=0.0)

    w = tl.load(w_ptr + oc, mask=cmask, other=0.0)
    bb = tl.load(b_ptr + oc, mask=cmask, other=0.0)

    if IS_CPG1:
        # each channel c normalized over its own HW spatial plane
        nHW = HW.to(tl.float32)
        s = tl.sum(tl.where(hwm[None, :], x, 0.0), axis=1)
        mean = s / nHW
        xc = tl.where(mask2, x - mean[:, None], 0.0)
        var = tl.sum(xc * xc, axis=1) / nHW
        rstd = 1.0 / tl.sqrt(var + eps)
        normed = (x * rstd[:, None] + (bb - mean * rstd)[:, None]) * w[:, None]
    else:
        # channel c in group g=c//CPG normalized over CPG*HW plane
        og = tl.arange(0, BLOCK_G)
        gmask = og < BG
        g_of_c = oc // CPG
        gw = (g_of_c[None, :] == og[:, None]) & cmask[None, :] & gmask[:, None]
        chsum = tl.sum(tl.where(hwm[None, :], x, 0.0), axis=1)
        chsq = tl.sum(tl.where(hwm[None, :], x * x, 0.0), axis=1)
        gsum_ch = tl.sum(tl.where(gw, chsum[None, :], 0.0), axis=1)
        gsum_sq = tl.sum(tl.where(gw, chsq[None, :], 0.0), axis=1)
        NG = (CPG * HW).to(tl.float32)
        gmean = gsum_ch / NG
        gvar = gsum_sq / NG - gmean * gmean
        gvar = tl.where(gvar > 0.0, gvar, 0.0)
        grstd = 1.0 / tl.sqrt(gvar + eps)
        mean_c = tl.sum(tl.where(gw, gmean[:, None], 0.0), axis=0)
        rstd_c = tl.sum(tl.where(gw, grstd[:, None], 0.0), axis=0)
        normed = (x * rstd_c[:, None] + (bb - mean_c * rstd_c)[:, None]) * w[:, None]

    # masked-out (padded) channels -> multiplicative identity so prefix product over valid c is exact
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
        G = self.num_groups
        CPG = C // G
        gn = self.group_norm
        w = gn.weight
        bb = gn.bias
        x32 = x.contiguous()
        out = torch.empty_like(x32)

        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_HW = triton.next_power_of_2(HW)
        IS_CPG1 = (CPG == 1)
        BG = C // CPG
        BLOCK_G = triton.next_power_of_2(BG) if (not IS_CPG1) else 2
        grid = (B,)

        _gn_cumprod_kernel[grid](
            x32, w, bb, out,
            C, G, HW, self.eps, CPG, BG,
            IS_CPG1=IS_CPG1,
            BLOCK_C=BLOCK_C,
            BLOCK_HW=BLOCK_HW,
            BLOCK_G=BLOCK_G,
        )
        return out
