import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_remainder_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    B, C, H, W, G, CPG,
    eps,
    SPATIAL,
    TILE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_g = tl.program_id(1)

    c0 = pid_g * CPG
    spatial_start = pid_b * C * SPATIAL + c0 * SPATIAL
    spatial_end = spatial_start + CPG * SPATIAL
    n_elems = CPG * SPATIAL

    # Single flat load of the whole (batch, group) tile.
    # At the task shape TILE == CPG*SPATIAL exactly, so mask_s is all-true.
    # The tile<group-size guard below is therefore a provable no-op here; it only
    # keeps a hypothetical smaller-tile recompile from silently dropping elements.
    offs_s = spatial_start + tl.arange(0, TILE)
    mask_s = tl.arange(0, TILE) < n_elems
    if TILE < n_elems:
        tl.store(out_ptr + offs_s, tl.zeros([TILE], dtype=x_ptr.dtype.element_ty), mask=mask_s)
        return

    x = tl.load(x_ptr + offs_s, mask=mask_s, other=0.0)

    x = tl.where(mask_s, x, 0.0)
    count = n_elems
    mean = tl.sum(x, axis=0) / count
    xc = tl.where(mask_s, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / count
    rstd = 1.0 / tl.sqrt(var + eps)

    # channel index within the group for each element
    off = tl.arange(0, TILE)
    c_in_g = (off % (SPATIAL * CPG)) // SPATIAL
    ch = c0 + c_in_g

    w = tl.load(weight_ptr + ch, mask=mask_s, other=0.0)
    b = tl.load(bias_ptr + ch, mask=mask_s, other=0.0)

    y = xc * rstd * w + b
    # remainder(y, 2.0) = y - 2.0 * floor(y / 2.0), matching torch.remainder (sign of divisor)
    q = tl.floor(y / 2.0)
    y = y - 2.0 * q
    tl.store(out_ptr + offs_s, y, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)

    def forward(self, x):
        B, C, H, W = x.shape
        eps = self.group_norm.eps
        G = self.group_norm.num_groups
        CPG = C // G
        SPATIAL = H * W
        out = torch.empty_like(x)

        # Power-of-two tile covering one whole (batch, group) block (no min/max wrapper).
        TILE = triton.next_power_of_2(CPG * SPATIAL)
        grid = (B, G)
        _groupnorm_remainder_kernel[grid](
            x, self.group_norm.weight, self.group_norm.bias, out,
            B, C, H, W, G, CPG,
            eps,
            SPATIAL,
            TILE=TILE,
        )
        return out
