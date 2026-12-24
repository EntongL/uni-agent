import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# BatchNorm2d + GroupNorm fused Triton kernel.
#
# Reference operator (inference mode):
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
#
# x is contiguous [N, C, H, W]; a contiguous channel c is the HW-long span
# [c*HW, (c+1)*HW).  Each program handles one channel and reduces its spatial
# stats, accumulates its group stats over the group's channels, then writes.
# ---------------------------------------------------------------------------


@triton.jit
def _bn_gn_kernel(
    x_ptr, rm_ptr, rv_ptr, gamma_ptr, beta_ptr, out_ptr,
    C, HW,
    N,
    num_groups,
    bn_eps,
    gn_eps,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    pid = tl.program_id(0)
    chpg = C // num_groups
    g = pid // chpg

    c = tl.arange(0, BLOCK_C)
    hw = tl.arange(0, BLOCK_HW)
    hw_mask = hw < HW

    # ---- Pass 1: per-channel mean / var of x over the spatial dims --------
    base = x_ptr + pid * HW
    s1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for off in range(0, HW, BLOCK_HW):
        off2 = off + hw
        m2 = off2 < HW
        v = tl.load(base + c[:, None] * HW + off2[None, :], mask=m2[None, :], other=0.0)
        v = v.to(tl.float32)
        s1 += tl.sum(v, axis=1)
        s2 += tl.sum(v * v, axis=1)

    inv_hw = 1.0 / HW
    mean_c = s1 * inv_hw
    var_c = s2 * inv_hw - mean_c * mean_c
    var_c = tl.maximum(var_c, 0.0)

    # ---- Pass 2: accumulate group statistics over its channels ------------
    rm_c = tl.load(rm_ptr + c)
    rv_c = tl.load(rv_ptr + c)
    bn_scale_c = 1.0 / tl.sqrt(rv_c + bn_eps)
    mean_c_prime = (mean_c - rm_c) * bn_scale_c
    var_c_prime = var_c * (bn_scale_c * bn_scale_c)

    gm = tl.sum(mean_c_prime)
    denom_g = N * chpg
    batch_var_term = (mean_c_prime * mean_c_prime) * (1.0 - (N - 1) / N)
    gv = tl.sum(var_c_prime + batch_var_term)

    # ---- Final group statistics -------------------------------------------
    mu_g = gm / chpg
    var_g = (gv + (chpg * mu_g * mu_g) * (1.0 - (denom_g - 1) / denom_g)) / denom_g
    var_g = tl.maximum(var_g, 0.0)
    scale_g = 1.0 / tl.sqrt(var_g + gn_eps)

    gamma_g = tl.load(gamma_ptr + g)
    beta_g = tl.load(beta_ptr + g)

    # ---- Elementwise output ------------------------------------------------
    out_base = out_ptr + pid * HW
    for off in range(0, HW, BLOCK_HW):
        off2 = off + hw
        m2 = off2 < HW
        v = tl.load(base + c[:, None] * HW + off2[None, :], mask=m2[None, :], other=0.0)
        x_prime = (v - rm_c[:, None]) * bn_scale_c[:, None]
        y = (x_prime - mu_g) * scale_g * gamma_g + beta_g
        tl.store(out_base + c[:, None] * HW + off2[None, :], y, mask=m2[None, :])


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

        HW = H * W
        BLOCK_HW = 256
        if HW < BLOCK_HW:
            BLOCK_HW = triton.next_power_of_2(HW)
        BLOCK_C = triton.next_power_of_2(C)

        _bn_gn_kernel[(C,)](
            x, running_mean, running_var, gamma, beta, out,
            C, HW,
            N,
            self.num_groups,
            self.bn_eps,
            self.gn_eps,
            BLOCK_C=BLOCK_C,
            BLOCK_HW=BLOCK_HW,
        )
        return out
