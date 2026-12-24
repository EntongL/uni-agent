import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_cumprod_cpg1_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C, HW, eps,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    # channels_per_group == 1 : each channel c is normalized over its HW spatial plane.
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

    nHW = HW.to(tl.float32)
    s = tl.sum(tl.where(hwm[None, :], x, 0.0), axis=1)
    mean = s / nHW
    xc = tl.where(mask2, x - mean[:, None], 0.0)
    var = tl.sum(xc * xc, axis=1) / nHW
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + oc, mask=cmask, other=0.0)
    bb = tl.load(b_ptr + oc, mask=cmask, other=0.0)
    # y = (x - mean) * rstd * w + bb * w  ==  x*rstd*w + (bb - mean*rstd)*w
    normed = (x * rstd[:, None] + (bb - mean * rstd)[:, None]) * w[:, None]

    # padded (masked-out) channels -> multiplicative identity so prefix product over valid c is exact
    normed = tl.where(cmask[:, None], normed, 1.0)
    cp = tl.cumprod(normed, axis=0)  # cp[c, hw] = prod_{c'<=c} normed[c', hw]
    cp = tl.where(cmask[:, None], cp, 0.0)

    optrs = base_out + oc[:, None] * HW + ohw[None, :]
    tl.store(optrs, cp, mask=mask2)


@triton.jit
def _gn_cumprod_general_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C, G, HW, eps, CPG,
    BG,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    # channels_per_group == CPG > 1 : channel c in group g=c//CPG normalized over CPG*HW plane.
    pid_b = tl.program_id(0).to(tl.int64)

    oc = tl.arange(0, BLOCK_C)
    ohw = tl.arange(0, BLOCK_HW)
    og = tl.arange(0, BLOCK_G)
    cmask = oc < C
    hwm = ohw < HW
    gmask = og < BG
    mask2 = cmask[:, None] & hwm[None, :]

    plane = C * HW
    base_in = x_ptr + pid_b * plane
    base_out = out_ptr + pid_b * plane

    ptrs = base_in + oc[:, None] * HW + ohw[None, :]
    x = tl.load(ptrs, mask=mask2, other=0.0)

    g_of_c = oc // CPG  # (BLOCK_C,)
    gw = (g_of_c[None, :] == og[:, None]) & cmask[None, :] & gmask[:, None]  # (BLOCK_G, BLOCK_C)

    chsum = tl.sum(tl.where(hwm[None, :], x, 0.0), axis=1)        # (BLOCK_C,)
    chsq = tl.sum(tl.where(hwm[None, :], x * x, 0.0), axis=1)     # (BLOCK_C,)
    gsum_ch = tl.sum(tl.where(gw, chsum[None, :], 0.0), axis=1)   # (BLOCK_G,)
    gsum_sq = tl.sum(tl.where(gw, chsq[None, :], 0.0), axis=1)    # (BLOCK_G,)
    NG = (CPG * HW).to(tl.float32)
    gmean = gsum_ch / NG
    gvar = gsum_sq / NG - gmean * gmean
    gvar = tl.where(gvar > 0.0, gvar, 0.0)
    grstd = 1.0 / tl.sqrt(gvar + eps)

    mean_c = tl.sum(tl.where(gw, gmean[:, None], 0.0), axis=0)    # (BLOCK_C,)
    rstd_c = tl.sum(tl.where(gw, grstd[:, None], 0.0), axis=0)    # (BLOCK_C,)

    w = tl.load(w_ptr + oc, mask=cmask, other=0.0)
    bb = tl.load(b_ptr + oc, mask=cmask, other=0.0)
    normed = (x * rstd_c[:, None] + (bb - mean_c * rstd_c)[:, None]) * w[:, None]

    normed = tl.where(cmask[:, None], normed, 1.0)
    cp = tl.cumprod(normed, axis=0)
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
        grid = (B,)

        if CPG == 1:
            _gn_cumprod_cpg1_kernel[grid](
                x32, w, bb, out,
                C, HW, self.eps,
                BLOCK_C=BLOCK_C,
                BLOCK_HW=BLOCK_HW,
            )
        else:
            BG = triton.cdiv(C, CPG)
            BLOCK_G = triton.next_power_of_2(BG)
            _gn_cumprod_general_kernel[grid](
                x32, w, bb, out,
                C, G, HW, self.eps, CPG,
                BG,
                BLOCK_C=BLOCK_C,
                BLOCK_HW=BLOCK_HW,
                BLOCK_G=BLOCK_G,
            )
        return out
