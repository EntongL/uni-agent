import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                      N, C, H, W, S, eps,
                      GROUPS,
                      BLOCK_S: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    g = c // GROUPS

    # group spatial offset within this (b, g): first channel of group is c0
    # element (b, cc, s) with cc = c0 + (cc - c0) ; s = h*W + w
    c0 = g * GROUPS
    # number of channels in this group
    nch = C // GROUPS
    # total elements in group = nch * S
    offs = tl.arange(0, BLOCK_S)

    sum1 = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    sum2 = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    total = 0

    for cc in tl.range(0, nch):
        base = ((b * C + (c0 + cc)) * S)
        for k in tl.range(0, S, BLOCK_S):
            idx = base + (k + offs)
            mask = (k + offs) < S
            x = tl.load(x_ptr + idx, mask=mask)
            sum1 += tl.sum(x)
            sum2 += tl.sum(x * x)
            total += S if (k + BLOCK_S) <= S else (S - k)

    mean = sum1 / total
    var = sum2 / total - mean * mean
    rstd = tl.rsqrt(var + eps)

    # store normalized
    for cc in tl.range(0, nch):
        base = ((b * C + (c0 + cc)) * S)
        for k in tl.range(0, S, BLOCK_S):
            idx = base + (k + offs)
            mask = (k + offs) < S
            x = tl.load(x_ptr + idx, mask=mask)
            w = tl.load(weight_ptr + c0 + cc)
            bias = tl.load(bias_ptr + c0 + cc)
            y = (x - mean) * rstd * w + bias
            tl.store(out_ptr + idx, y, mask=mask)


@triton.jit
def _layernorm_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                      N, C, H, W, S, eps,
                      BLOCK_S: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    offs = tl.arange(0, BLOCK_S)
    mask = offs < S

    base = (b * C + c) * S
    x = tl.load(x_ptr + base + offs, mask=mask)
    mean = tl.sum(x) / S
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc) / S
    rstd = tl.rsqrt(var + eps)

    w = tl.load(weight_ptr + offs, mask=mask)
    bias = tl.load(bias_ptr + offs, mask=mask)
    y = xc * rstd * w + bias
    tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, normalized_shape, eps, affine):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels, eps=eps, affine=affine)
        self.layer_norm = nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=affine)
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        self.normalized_shape = tuple(normalized_shape)

    def forward(self, x):
        N, C, H, W = x.shape
        S = H * W
        G = self.num_groups

        gn_out = torch.empty_like(x)
        BLOCK_S = 128
        _groupnorm_kernel[(N, C)](
            x, self.group_norm.weight, self.group_norm.bias, gn_out,
            N, C, H, W, S, self.eps, G,
            BLOCK_S=BLOCK_S,
        )

        ln_out = torch.empty_like(gn_out)
        BLOCK_S2 = triton.next_power_of_2(S)
        _layernorm_kernel[(N, C)](
            gn_out, self.layer_norm.weight, self.layer_norm.bias, ln_out,
            N, C, H, W, S, self.eps,
            BLOCK_S=BLOCK_S2,
        )
        return ln_out
