import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_ln_kernel(
    x_ptr, weight_ptr, bias_ptr, lw_ptr, lb_ptr, out_ptr,
    B, C, HW,
    NUM_GROUPS,
    eps,
    AFFINE: tl.constexpr,
    LN_AFFINE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    # ---- GroupNorm statistics for this (batch, channel) ----
    # contiguous segment for this channel: HW elements
    base = pid_b * C * HW + pid_c * HW
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW

    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    x = x.to(tl.float32)
    mean = tl.sum(x, axis=0) / HW
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / HW
    rstd = 1.0 / tl.sqrt(var + eps)

    if AFFINE:
        w = tl.load(weight_ptr + pid_c).to(tl.float32)
        b = tl.load(bias_ptr + pid_c).to(tl.float32)
    else:
        w = 1.0
        b = 0.0

    gn = (xc * rstd) * w + b  # normalized (B,C,HW)

    # ---- LayerNorm over HW (32*32), per (batch, channel) ----
    lmean = tl.sum(gn, axis=0) / HW
    gnc = tl.where(mask, gn - lmean, 0.0)
    lvar = tl.sum(gnc * gnc, axis=0) / HW
    lrstd = 1.0 / tl.sqrt(lvar + eps)

    if LN_AFFINE:
        lw = tl.load(lw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        lb = tl.load(lb_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    else:
        lw = tl.where(mask, 1.0, 0.0)
        lb = tl.where(mask, 0.0, 0.0)

    out = (gnc * lrstd) * lw + lb

    tl.store(out_ptr + base + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, normalized_shape, eps, affine):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels, eps=eps, affine=affine)
        self.layer_norm = nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=affine)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        eps = float(self.group_norm.eps)
        AFFINE = self.group_norm.weight is not None
        LN_AFFINE = self.layer_norm.weight is not None

        if AFFINE:
            w = self.group_norm.weight
            b = self.group_norm.bias
        else:
            w = x
            b = x
        if LN_AFFINE:
            lw = self.layer_norm.weight
            lb = self.layer_norm.bias
        else:
            lw = x
            lb = x

        grid = (B, C)
        _gn_ln_kernel[grid](
            x, w, b, lw, lb, out,
            B, C, HW,
            C,
            eps,
            AFFINE=AFFINE,
            LN_AFFINE=LN_AFFINE,
            BLOCK_SIZE=triton.next_power_of_2(HW),
        )
        return out
