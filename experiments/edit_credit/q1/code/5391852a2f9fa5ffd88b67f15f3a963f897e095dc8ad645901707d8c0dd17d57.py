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
    N, C, HW,
    num_groups,
    c_per_group,
    eps,
):
    # 1D grid over the flattened (N, C, HW) spatial index. No tl.sum reduction
    # is used: group statistics are accumulated with scalar loads so the kernel
    # is portable to the Ascend (CANN) Triton backend.
    pid = tl.program_id(0)

    # channel and spatial position of this element
    c = pid // HW
    h = pid % HW

    # group id of this channel and its channels
    gid = c // c_per_group
    c0 = gid * c_per_group

    # ---- group mean / variance via scalar loads (no tile reduction) ----
    s1 = 0.0
    s2 = 0.0
    for cc in range(0, c_per_group):
        ch = c0 + cc
        for k in range(0, HW):
            base = (N * C + ch) * HW + k
            v = tl.load(x_ptr + base).to(tl.float32)
            s1 += v
            s2 += v * v

    total = c_per_group * HW
    mean = s1 / total
    var = s2 / total - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- normalize this element, scale/shift, store ----
    v = tl.load(x_ptr + pid).to(tl.float32)
    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)
    y = (v - mean) * rstd * w + b
    tl.store(out_ptr + pid, y)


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
        grid = (N * C * HW,)
        _group_norm_kernel[grid](
            x,
            weight,
            bias,
            out,
            N, C, HW,
            self.num_groups,
            c_per_group,
            eps,
            num_warps=4,
        )
        return out

    def forward(self, x):
        x = self._run_gn(x, self.group_norm1.weight, self.group_norm1.bias)
        x = self._run_gn(x, self.group_norm2.weight, self.group_norm2.bias)
        return x
