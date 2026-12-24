import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C, HW, channels_per_group,
    eps,
    BLOCK: tl.constexpr,
):
    # One program per (N, G) group. The group spans a contiguous region of
    # (channels_per_group * HW) elements, so we can reduce and apply with a
    # single linear index into that region.
    pid = tl.program_id(0)
    G = C // channels_per_group
    n = pid // G
    g = pid % G

    group_size = channels_per_group * HW
    region = x_ptr + n * C * HW + g * channels_per_group * HW
    orow = out_ptr + n * C * HW + g * channels_per_group * HW

    # Pass 1: mean and variance over the whole group.
    s = 0.0
    sq = 0.0
    offs = tl.arange(0, BLOCK)
    for start in range(0, group_size, BLOCK):
        idx = start + offs
        mask = idx < group_size
        v = tl.load(region + idx, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(v)
        sq += tl.sum(v * v)

    count = group_size
    mean = s / count
    var = sq / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # Pass 2: normalize and apply the per-channel affine transform.
    for start in range(0, group_size, BLOCK):
        idx = start + offs
        mask = idx < group_size
        v = tl.load(region + idx, mask=mask, other=0.0).to(tl.float32)
        c = (g * channels_per_group) + (idx // HW)
        w = tl.load(w_ptr + c, mask=mask, other=0.0).to(tl.float32)
        bb = tl.load(b_ptr + c, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + bb
        tl.store(orow + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.group_norm1 = nn.GroupNorm(num_groups, num_channels)
        self.group_norm2 = nn.GroupNorm(num_groups, num_channels)

    def _gn(self, x, gn):
        N, C, H, W = x.shape
        HW = H * W
        cpg = C // gn.num_groups
        x = x.contiguous()
        out = torch.empty_like(x)
        _group_norm_kernel[(N * gn.num_groups,)](
            x, gn.weight, gn.bias, out,
            C, HW, cpg, 1e-5,
            BLOCK=1024,
        )
        return out

    def forward(self, x):
        x = self._gn(x, self.group_norm1)
        x = self._gn(x, self.group_norm2)
        return x
