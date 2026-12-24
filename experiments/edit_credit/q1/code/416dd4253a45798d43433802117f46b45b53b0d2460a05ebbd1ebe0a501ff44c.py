import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_ln_kernel(
    x_ptr, gn_w_ptr, gn_b_ptr, ln_w_ptr, ln_b_ptr, out_ptr,
    C, H, W, num_groups, eps,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, channel) pair
    batch = pid // C
    ch = pid % C

    base = (batch * C + ch) * H * W
    rows = tl.arange(0, BLOCK_H)
    cols = tl.arange(0, BLOCK_W)
    vals = tl.load(x_ptr + base + rows[:, None] * W + cols[None, :])

    # GroupNorm: normalize over H*W for this (batch, channel)
    mean = tl.sum(vals) / (H * W)
    centered = vals - mean
    var = tl.sum(centered * centered) / (H * W)
    inv_std = 1.0 / tl.sqrt(var + eps)
    normalized = centered * inv_std

    # apply GroupNorm affine (per-channel weight/bias)
    gn_w = tl.load(gn_w_ptr + ch)
    gn_b = tl.load(gn_b_ptr + ch)
    gn_out = normalized * gn_w + gn_b

    # LayerNorm: normalize over the last normalized_shape dims (H, W)
    mean2 = tl.sum(gn_out) / (H * W)
    centered2 = gn_out - mean2
    var2 = tl.sum(centered2 * centered2) / (H * W)
    inv_std2 = 1.0 / tl.sqrt(var2 + eps)
    normalized2 = centered2 * inv_std2

    # apply LayerNorm affine (per-element weight/bias, shape [H, W])
    ln_w = tl.load(ln_w_ptr + rows[:, None] * W + cols[None, :])
    ln_b = tl.load(ln_b_ptr + rows[:, None] * W + cols[None, :])
    result = normalized2 * ln_w + ln_b

    tl.store(out_ptr + base + rows[:, None] * W + cols[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, normalized_shape, eps, affine):
        super().__init__()
        self.eps = eps
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.normalized_shape = normalized_shape
        self.group_norm = nn.GroupNorm(num_groups, num_channels, eps=eps, affine=affine)
        self.layer_norm = nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=affine)

    def forward(self, x):
        out = torch.empty_like(x)
        C = self.num_channels
        H, W = self.normalized_shape
        N = x.shape[0]
        grid = (N * C,)
        _gn_ln_kernel[grid](
            x, self.group_norm.weight, self.group_norm.bias,
            self.layer_norm.weight, self.layer_norm.bias, out,
            C, H, W, self.num_groups, self.eps,
            BLOCK_H=H, BLOCK_W=W,
        )
        return out
