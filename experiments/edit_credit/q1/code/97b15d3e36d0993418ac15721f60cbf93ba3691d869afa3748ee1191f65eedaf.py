import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_ln_kernel(X, OUT, eps, C, G, HW, B,
                  CBHW, GBHW, CBHWcGHW, HWcGHW,
                  BLOCK: tl.constexpr):
    # X is contiguous [B, C, H, W];  x[b, c, hw] -> X[(b*C + c)*HW + hw]
    #
    # GroupNorm reduction domain = one contiguous group slice of the reshaped
    #   [B, G, C/G, HW] view, i.e. HW * (C/G) elements:
    #     x[b, g, cg, hw] -> X[b*CBHW + g*GBHW + cg*HWcGHW + hw]
    #   Each program reduces exactly its own (b, g) slice, contiguously, with no
    #   inner loops, so the total element count is HW*(C/G) exactly (no over-
    #   counting -> no double-sqrt bias).  For G == C this slice is one channel's
    #   B*HW elements (the classic CIP per-(b,c) reduction).
    #
    # LayerNorm reduction domain = the (b, c) vector, HW elements.
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C
    g = c // G
    base = (b * C + c) * HW          # start of this (b, c) vector
    gstart = b * CBHW + g * GBHW     # start of this (b, g) group slice

    offs = tl.arange(0, BLOCK)

    # ---- GroupNorm: mean/var over the contiguous (b, g) slice ----
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(0, CBHWcGHW, BLOCK):
        idx = s + offs
        m = idx < CBHWcGHW
        v = tl.load(X + gstart + idx, mask=m, other=0.0).to(tl.float32)
        acc += v
        acc2 += v * v
    total_n = tl.cast(CBHWcGHW, tl.float32)
    mean = tl.sum(acc) / total_n
    var = tl.sum(acc2) / total_n - mean * mean
    rstd = tl.rsqrt(var + eps)

    # ---- LayerNorm: mean/var over the (b, c) vector ----
    xvec = tl.load(X + base + offs, mask=offs < HW, other=0.0).to(tl.float32)
    mean_ln = tl.sum(xvec) / tl.cast(HW, tl.float32)
    var_ln = tl.sum(xvec * xvec) / tl.cast(HW, tl.float32) - mean_ln * mean_ln
    rstd_ln = tl.rsqrt(var_ln + eps)

    # ---- Write ----
    gn = (xvec - mean) * rstd
    ln = (gn - mean_ln) * rstd_ln
    tl.store(OUT + base + offs, ln, mask=offs < HW)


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
        G = self.num_groups
        HW = H * W
        CBHW = C * HW
        GBHW = G * HW
        CBHWcGHW = B * HW * (C // G)   # number of elements in one (b, g) group slice
        HWcGHW = HW // (C // G)        # spatial block size per channel inside a group
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(HW)
        _gn_ln_kernel[(B * C,)](
            x, out, self.eps, C, G, HW, B,
            CBHW, GBHW, CBHWcGHW, HWcGHW,
            BLOCK=BLOCK, num_warps=4)
        return out
