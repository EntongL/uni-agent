import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    C, HW,
    num_groups,
    c_per_group,
    eps,
    BLOCK: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_g = tl.program_id(1)

    # spatial offsets for this channel
    offs = tl.arange(0, BLOCK)
    mask = offs < HW

    base = pid_c * HW
    v = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)

    # group id of this channel
    gid = pid_c // c_per_group

    # accumulate sum / sumsq across the whole group (channels in group x HW)
    s1 = tl.zeros([BLOCK], dtype=tl.float32)
    s2 = tl.zeros([BLOCK], dtype=tl.float32)
    for cc in range(0, c_per_group):
        ch = gid * c_per_group + cc
        vb = tl.load(x_ptr + ch * HW + offs, mask=mask, other=0.0).to(tl.float32)
        s1 += vb
        s2 += vb * vb

    total = c_per_group * HW
    mean = tl.sum(s1) / total
    var = tl.sum(s2) / total - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(weight_ptr + pid_c).to(tl.float32)
    b = tl.load(bias_ptr + pid_c).to(tl.float32)

    y = (v - mean) * rstd * w + b
    tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.group_norm1 = nn.GroupNorm(num_groups, num_channels)
        self.group_norm2 = nn.GroupNorm(num_groups, num_channels)

    def _run_gn(self, x, weight, bias, eps=1e-5):
        N, C, H, W = x.shape
        HW = H * W
        c_per_group = C // self.num_groups
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (C, self.num_groups)
        _group_norm_kernel[grid](
            x,
            weight,
            bias,
            out,
            C, HW,
            self.num_groups,
            c_per_group,
            eps,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out

    def forward(self, x):
        x = self._run_gn(x, self.group_norm1.weight, self.group_norm1.bias)
        x = self._run_gn(x, self.group_norm2.weight, self.group_norm2.bias)
        return x
