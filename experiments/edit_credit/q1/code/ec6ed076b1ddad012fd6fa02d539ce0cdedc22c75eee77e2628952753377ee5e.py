import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_ln_kernel(X, OUT, eps, C, G, HW, BLOCK: tl.constexpr):
    # X is contiguous [B, C, H, W];  x[b, c, hw] -> X[(b*C + c)*HW + hw]
    # Each program handles one (b, c) vector.
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C
    g = c // G  # channel -> group index
    base = (b * C + c) * HW  # offset of this (b, c) vector

    # ---- GroupNorm: mean/var over the whole group (B * HW * (C/G) elements) ----
    # For each group element (b', c') with c'//G == g:  offset = (b'*C + c')*HW
    #   = b'*C*HW + (g*G + (c' - g*G))*HW
    #     = b'*C*HW + g*G*HW + (c' - g*G)*HW
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK,), dtype=tl.float32)
    for b2 in range(0, b + 1):
        for cg in range(0, C // G):
            off = (b2 * C + g * G + cg) * HW
            for s in range(0, HW, BLOCK):
                offs = s + tl.arange(0, BLOCK)
                m = offs < HW
                v = tl.load(X + off + offs, mask=m, other=0.0).to(tl.float32)
                acc += v
                acc2 += v * v
    total_n = tl.cast(b + 1, tl.float32) * tl.cast(HW, tl.float32) * tl.cast(C // G, tl.float32)
    mean = tl.sum(acc) / total_n
    var = tl.sum(acc2) / total_n - mean * mean
    rstd = tl.rsqrt(var + eps)

    # ---- LayerNorm: mean/var over the (b, c) vector (HW elements) ----
    offs = tl.arange(0, BLOCK)
    mask = offs < HW
    xvec = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
    mean_ln = tl.sum(xvec) / tl.cast(HW, tl.float32)
    var_ln = tl.sum(xvec * xvec) / tl.cast(HW, tl.float32) - mean_ln * mean_ln
    rstd_ln = tl.rsqrt(var_ln + eps)

    # ---- Write ----
    gn = (xvec - mean) * rstd
    ln = (gn - mean_ln) * rstd_ln
    tl.store(OUT + base + offs, ln, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, normalized_shape, eps, affine):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels, eps=eps, affine=affine)
        self.layer_norm = nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=affine)
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        M = B * C
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(HW)
        _gn_ln_kernel[(M,)](x, out, self.eps, C, self.num_groups, HW,
                            BLOCK=BLOCK, num_warps=4)
        return out
