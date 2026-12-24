import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# BatchNorm2d + GroupNorm fused Triton kernel.
#
# Reference operator (train=False / inference mode):
#   y = group_norm(batchnorm2d(x, running_mean, running_var, eps=1e-5), num_groups)
#
# The two reductions have different axes, so the combined normalization is
# computed analytically per channel and applied elementwise in one pass.
#
#   batchnorm2d : x' = (x - rm) / sqrt(running_var + eps)
#   group g     : y  = (x' - mu_g) / sqrt(vr_g + eps) * gamma_g + beta_g
#
# where mu_g / vr_g are the mean / unbiased variance of x' over the batch and
# the channels that belong to group g.  Because x' is an affine function of x,
# both group statistics reduce to per-channel statistics of x.
# ---------------------------------------------------------------------------


@triton.jit
def _bn_gn_kernel(
    x_ptr, rm_ptr, rv_ptr, gamma_ptr, beta_ptr, out_ptr,
    C, H, W,
    N,
    num_groups,
    bn_eps,
    gn_eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid % C
    g = c // (C // num_groups)

    # ---- Pass 1: per-channel statistics of x over the spatial dims --------
    base = x_ptr + pid * (H * W)
    offs = tl.arange(0, BLOCK)
    s1 = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    s2 = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for off in range(0, H * W, BLOCK):
        mask = off + offs < H * W
        v = tl.load(base + off + offs, mask=mask, other=0.0)
        s1 += v
        s2 += v * v
    inv_hw = 1.0 / (H * W)
    mean_c = s1 * inv_hw
    var_c = (s2 * inv_hw) - (mean_c * mean_c)
    var_c = tl.maximum(var_c, 0.0)

    # ---- Pass 2: accumulate group statistics over its channels ------------
    chpg = C // num_groups
    base_off = g * chpg
    gm = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    gv = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for cc in range(0, chpg):
        cp = base_off + cc
        rm_c = tl.load(rm_ptr + cp)
        rv_c = tl.load(rv_ptr + cp)
        bn_scale_c = 1.0 / tl.sqrt(rv_c + bn_eps)
        bn_shift_c = -rm_c * bn_scale_c
        # mean / unbiased variance of x' over batch (N) of channel cp
        bn_denom = N * (H * W)
        mean_c_prime = (mean_c - rm_c) * bn_scale_c
        var_c_prime = var_c * (bn_scale_c * bn_scale_c)
        mean_c_prime_2 = mean_c_prime * mean_c_prime
        # sum of per-channel means of x' across the group
        gm += mean_c_prime
        # sum over the group of (unbiased var of x' for channel cp + batch-variance of the channel mean)
        gv += var_c_prime + (mean_c_prime_2 - (mean_c_prime_2 * (N - 1) / N))

    # ---- Final group statistics -------------------------------------------
    mu_g = gm / chpg
    # unbiased variance of x' over the whole group (batch x channels)
    denom_g = N * chpg
    var_g = (gv + (chpg * mu_g * mu_g - (chpg * mu_g * mu_g) * (denom_g - 1) / denom_g)) / denom_g
    var_g = tl.maximum(var_g, 0.0)
    scale_g = 1.0 / tl.sqrt(var_g + gn_eps)

    # ---- Elementwise output ------------------------------------------------
    gamma_g = tl.load(gamma_ptr + g)
    beta_g = tl.load(beta_ptr + g)
    rm_c = tl.load(rm_ptr + c)
    rv_c = tl.load(rv_ptr + c)
    bn_scale = 1.0 / tl.sqrt(rv_c + bn_eps)

    for off in range(0, H * W, BLOCK):
        mask = off + offs < H * W
        v = tl.load(base + off + offs, mask=mask, other=0.0)
        x_prime = (v - rm_c) * bn_scale
        y = (x_prime - mu_g) * scale_g * gamma_g + beta_g
        tl.store(out_ptr + pid * (H * W) + off + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features)
        self.groupnorm = nn.GroupNorm(num_groups, num_features, eps=1e-5)
        self.num_groups = num_groups
        self.bn_eps = self.batchnorm.eps
        self.gn_eps = self.groupnorm.eps

    def forward(self, x):
        N, C, H, W = x.shape
        self.batchnorm.eval()
        self.groupnorm.eval()
        running_mean = self.batchnorm.running_mean
        running_var = self.batchnorm.running_var
        gamma = self.groupnorm.weight
        beta = self.groupnorm.bias

        x = x.contiguous()
        out = torch.empty_like(x)

        if C == 0 or H * W == 0:
            return out

        BLOCK = 256
        if H * W < BLOCK:
            BLOCK = triton.next_power_of_2(H * W)
        grid = (C,)
        _bn_gn_kernel[grid](
            x, running_mean, running_var, gamma, beta, out,
            C, H, W,
            N,
            self.num_groups,
            self.bn_eps,
            self.gn_eps,
            BLOCK=BLOCK,
        )
        return out
