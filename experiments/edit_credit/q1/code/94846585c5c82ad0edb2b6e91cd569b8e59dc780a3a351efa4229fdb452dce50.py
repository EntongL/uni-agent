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
    # Grid: (N*C,). One program per (N, C) channel. The weight/bias is a
    # scalar for the channel, and the channel data is a contiguous HW block.
    pid = tl.program_id(0)
    C = C
    G = C // channels_per_group
    n = pid // C
    c = pid % C
    g = c // channels_per_group

    mean = tl.load(mean_ptr + n * G + g)
    rstd = tl.load(rstd_ptr + n * G + g)
    w = tl.load(w_ptr + c).to(tl.float32)
    bb = tl.load(b_ptr + c).to(tl.float32)

    base = x_ptr + pid * HW
    obase = out_ptr + pid * HW

    offs = tl.arange(0, BLOCK)
    for start in range(0, HW, BLOCK):
        idx = start + offs
        mask = idx < HW
        v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + bb
        tl.store(obase + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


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
        _gn_apply[(N * C,)](
            x, gn.weight, gn.bias, out, mean, rstd, C, HW, cpg, BLOCK=1024,
        )
        return out

    def forward(self, x):
        x = self._gn(x, self.group_norm1)
        x = self._gn(x, self.group_norm2)
        return x
