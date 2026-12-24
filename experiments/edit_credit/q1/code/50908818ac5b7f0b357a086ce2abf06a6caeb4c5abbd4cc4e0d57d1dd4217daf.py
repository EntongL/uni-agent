import torch
import triton
import triton.language as tl


@triton.jit
def _groupnorm_layernorm_kernel(
    x_ptr, gn_weight_ptr, gn_bias_ptr, ln_weight_ptr, ln_bias_ptr,
    num_channels, spatial_size, eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    channel = pid % num_channels

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < spatial_size
    plane = tl.load(x_ptr + pid * spatial_size + offs, mask=mask, other=0.0)

    # GroupNorm: normalize over the plane
    mean = tl.sum(plane) / spatial_size
    x_centered = plane - mean
    var = tl.sum(x_centered * x_centered) / spatial_size
    std = tl.sqrt(var + eps)
    x_gn = x_centered / std
    gn_w = tl.load(gn_weight_ptr + channel)
    gn_b = tl.load(gn_bias_ptr + channel)
    x_gn = x_gn * gn_w + gn_b

    # LayerNorm: normalize over the plane (same spatial dims)
    mean2 = tl.sum(x_gn) / spatial_size
    x_gn_centered = x_gn - mean2
    var2 = tl.sum(x_gn_centered * x_gn_centered) / spatial_size
    std2 = tl.sqrt(var2 + eps)
    x_ln = x_gn_centered / std2
    ln_w = tl.load(ln_weight_ptr + offs, mask=mask, other=1.0)
    ln_b = tl.load(ln_bias_ptr + offs, mask=mask, other=0.0)
    x_ln = x_ln * ln_w + ln_b

    tl.store(x_ptr + pid * spatial_size + offs, x_ln, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_groups, num_channels, normalized_shape, eps, affine):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.affine = affine
        self.group_norm = torch.nn.GroupNorm(num_groups, num_channels, eps=eps, affine=affine)
        self.layer_norm = torch.nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=affine)

    def forward(self, x):
        num_channels = self.num_channels
        spatial_size = x.shape[-2] * x.shape[-1]
        batch = x.shape[0]
        grid = (batch * num_channels,)
        _groupnorm_layernorm_kernel[grid](
            x, self.group_norm.weight, self.group_norm.bias,
            self.layer_norm.weight, self.layer_norm.bias,
            num_channels, spatial_size, self.eps,
            BLOCK_SIZE=spatial_size,
        )
        return x
