import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_ln_kernel(
    x_ptr, gn_w_ptr, gn_b_ptr, ln_w_ptr, ln_b_ptr, out_ptr,
    C, eps,
    TILE_H: tl.constexpr, TILE_W: tl.constexpr,
):
    pid = tl.program_id(0)
    channel = pid % C
    batch = pid // C

    idx = batch * C + channel
    x_base = x_ptr + idx * TILE_H * TILE_W
    rows = tl.arange(0, TILE_H)
    cols = tl.arange(0, TILE_W)
    vals = tl.load(x_base + rows[:, None] * TILE_W + cols[None, :])

    # GroupNorm: normalize over (H, W) for this channel
    mean_gn = tl.sum(vals) / (TILE_H * TILE_W)
    diff = vals - mean_gn
    var_gn = tl.sum(diff * diff) / (TILE_H * TILE_W)
    std_gn = tl.sqrt(var_gn + eps)

    gn_w = tl.load(gn_w_ptr + channel)
    gn_b = tl.load(gn_b_ptr + channel)
    gn_out = diff / std_gn * gn_w + gn_b

    # LayerNorm: normalize over (H, W)
    mean_ln = tl.sum(gn_out) / (TILE_H * TILE_W)
    diff_ln = gn_out - mean_ln
    var_ln = tl.sum(diff_ln * diff_ln) / (TILE_H * TILE_W)
    std_ln = tl.sqrt(var_ln + eps)

    ln_w = tl.load(ln_w_ptr + rows[:, None] * TILE_W + cols[None, :])
    ln_b = tl.load(ln_b_ptr + rows[:, None] * TILE_W + cols[None, :])
    result = diff_ln / std_ln * ln_w + ln_b

    out_base = out_ptr + idx * TILE_H * TILE_W
    tl.store(out_base + rows[:, None] * TILE_W + cols[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, normalized_shape, eps, affine):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels, eps=eps, affine=affine)
        self.layer_norm = nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=affine)
        self.eps = eps

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        grid = (B * C,)
        _gn_ln_kernel[grid](x, self.group_norm.weight, self.group_norm.bias,
                            self.layer_norm.weight, self.layer_norm.bias, out,
                            C, self.eps,
                            TILE_H=H, TILE_W=W)
        return out
