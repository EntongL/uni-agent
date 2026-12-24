import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_ln_kernel(X, GN_G, GN_B, LN_G, LN_B, OUT,
                  C, HW, CPG, EPS,
                  GN_AFFINE, LN_AFFINE,
                  BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C
    c0 = (c // CPG) * CPG

    offs_hw = tl.arange(0, BLOCK)
    hw_mask = offs_hw < HW
    base = X + ((b * C + c) * HW)

    # ---- GroupNorm: mean/var over (C_per_group, HW) ----
    gn_acc = tl.zeros([BLOCK], tl.float32)
    gn_acc2 = tl.zeros([BLOCK], tl.float32)
    for k in tl.static_range(CPG):
        v = tl.load(X + ((b * C + (c0 + k)) * HW) + offs_hw, mask=hw_mask, other=0.0).to(tl.float32)
        gn_acc += v
        gn_acc2 += v * v
    gn_cnt = CPG * HW
    gn_mean = tl.sum(gn_acc) / gn_cnt
    gn_var = tl.sum(gn_acc2) / gn_cnt - gn_mean * gn_mean
    gn_rstd = 1.0 / tl.sqrt(gn_var + EPS)

    g = c // CPG
    g_g = tl.load(GN_G + g) if GN_AFFINE else 1.0
    g_b = tl.load(GN_B + g) if GN_AFFINE else 0.0

    # ---- LayerNorm affine (per output channel) ----
    ln_g = tl.load(LN_G + c) if LN_AFFINE else 1.0
    ln_b = tl.load(LN_B + c) if LN_AFFINE else 0.0

    # ---- LN(gn_out) over HW ----
    x = tl.load(base + offs_hw, mask=hw_mask, other=0.0).to(tl.float32)
    ln_cnt = HW
    gn_norm = (x - gn_mean) * gn_rstd
    gnorm_aff = gn_norm * g_g + g_b
    ga_mean = tl.sum(gnorm_aff) / ln_cnt
    ga_c = gnorm_aff - ga_mean
    ga_var = tl.sum(ga_c * ga_c) / ln_cnt
    ga_rstd = 1.0 / tl.sqrt(ga_var + EPS)
    out = (ga_c * ga_rstd) * ln_g + ln_b

    tl.store(OUT + ((b * C + c) * HW) + offs_hw, out.to(OUT.dtype.element_ty), mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, normalized_shape, eps, affine):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels, eps=eps, affine=affine)
        self.layer_norm = nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=affine)
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.affine = affine

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        CPG = C // self.num_groups
        out = torch.empty_like(x)
        gn_g = self.group_norm.weight
        gn_b = self.group_norm.bias
        ln_g = self.layer_norm.weight
        ln_b = self.layer_norm.bias
        gn_affine = gn_g is not None
        ln_affine = ln_g is not None
        if not gn_affine:
            gn_g = torch.ones(1, device=x.device, dtype=x.dtype)
            gn_b = torch.zeros(1, device=x.device, dtype=x.dtype)
        if not ln_affine:
            ln_g = torch.ones(1, device=x.device, dtype=x.dtype)
            ln_b = torch.zeros(1, device=x.device, dtype=x.dtype)

        BLOCK = triton.next_power_of_2(HW)
        _gn_ln_kernel[(B * C,)](
            x, gn_g, gn_b, ln_g, ln_b, out,
            C, HW, CPG, self.eps,
            gn_affine, ln_affine,
            BLOCK=BLOCK,
        )
        return out
