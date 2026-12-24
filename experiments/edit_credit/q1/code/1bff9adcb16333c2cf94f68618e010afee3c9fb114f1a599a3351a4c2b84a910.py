import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_reduce(
    x_ptr, mean_ptr, rstd_ptr,
    C, HW, channels_per_group,
    eps,
    BLOCK: tl.constexpr,
):
    # One program per (N, G) group. The group is a contiguous region of
    # (channels_per_group * HW) elements.
    pid = tl.program_id(0)
    G = C // channels_per_group
    n = pid // G
    g = pid % G

    group_size = channels_per_group * HW
    region = x_ptr + n * C * HW + g * channels_per_group * HW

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

    tl.store(mean_ptr + pid, mean)
    tl.store(rstd_ptr + pid, rstd)


@triton.jit
def _gn_apply(
    x_ptr, w_ptr, b_ptr, out_ptr, mean_ptr, rstd_ptr,
    C, HW, channels_per_group,
    BLOCK: tl.constexpr,
):
    # Grid: (N*G, num_hw_blocks). Each program normalizes a tile of one group.
    pid_ng = tl.program_id(0)
    pid_hw = tl.program_id(1)
    G = C // channels_per_group
    g = pid_ng % G

    mean = tl.load(mean_ptr + pid_ng)
    rstd = tl.load(rstd_ptr + pid_ng)

    group_size = channels_per_group * HW
    region = x_ptr + pid_ng * group_size
    orow = out_ptr + pid_ng * group_size

    idx = pid_hw * BLOCK + tl.arange(0, BLOCK)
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
        NG = N * gn.num_groups
        x = x.contiguous()

        mean = torch.empty(NG, dtype=torch.float32, device=x.device)
        rstd = torch.empty(NG, dtype=torch.float32, device=x.device)
        _gn_reduce[(NG,)](x, mean, rstd, C, HW, cpg, 1e-5, BLOCK=1024)

        out = torch.empty_like(x)
        group_size = cpg * HW
        num_hw_blocks = triton.cdiv(group_size, 1024)
        _gn_apply[(NG, num_hw_blocks)](
            x, gn.weight, gn.bias, out, mean, rstd, C, HW, cpg, BLOCK=1024,
        )
        return out

    def forward(self, x):
        x = self._gn(x, self.group_norm1)
        x = self._gn(x, self.group_norm2)
        return x
