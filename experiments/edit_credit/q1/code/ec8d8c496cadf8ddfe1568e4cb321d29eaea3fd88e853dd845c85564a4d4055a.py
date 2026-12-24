import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_layernorm_kernel(
    x_ptr, gn_weight_ptr, gn_bias_ptr, ln_weight_ptr, ln_bias_ptr, out_ptr,
    C, HW, eps,
    BLOCK_HW: tl.constexpr,
):
    # Each program handles one (n, c) pair via 2D grid
    n = tl.program_id(0)
    c = tl.program_id(1)

    # x shape: (N, C, H, W), HW = H * W
    base = (n * C + c) * HW

    # Load the entire HW block for this (n, c)
    offs = tl.arange(0, BLOCK_HW)
    data = tl.load(x_ptr + base + offs)

    # GroupNorm: normalize over spatial dims for this channel
    mean_gn = tl.sum(data) / HW
    diff = data - mean_gn
    var_gn = tl.sum(diff * diff) / HW
    std_gn = tl.sqrt(var_gn + eps)
    normed_gn = diff / std_gn

    # Apply GroupNorm affine
    gn_w = tl.load(gn_weight_ptr + c)
    gn_b = tl.load(gn_bias_ptr + c)
    gn_out = normed_gn * gn_w + gn_b

    # LayerNorm: normalize over the last 2 dims (H, W) for this (n, c)
    mean_ln = tl.sum(gn_out) / HW
    diff_ln = gn_out - mean_ln
    var_ln = tl.sum(diff_ln * diff_ln) / HW
    std_ln = tl.sqrt(var_ln + eps)
    normed_ln = diff_ln / std_ln

    # Apply LayerNorm affine
    ln_w = tl.load(ln_weight_ptr + offs)
    ln_b = tl.load(ln_bias_ptr + offs)
    result = normed_ln * ln_w + ln_b

    tl.store(out_ptr + base + offs, result)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, normalized_shape, eps, affine):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels, eps=eps, affine=affine)
        self.layer_norm = nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=affine)
        self.eps = eps
        self.HW = normalized_shape[0] * normalized_shape[1]
        self.C = num_channels

    def forward(self, x):
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        grid = (N, C)
        _groupnorm_layernorm_kernel[grid](
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            self.layer_norm.weight,
            self.layer_norm.bias,
            out,
            C,
            self.HW,
            self.eps,
            BLOCK_HW=self.HW,
        )
        return out
