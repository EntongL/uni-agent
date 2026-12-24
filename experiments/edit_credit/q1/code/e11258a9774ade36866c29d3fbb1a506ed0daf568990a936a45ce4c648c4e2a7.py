import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(
    x_ptr,
    mean_ptr,
    rstd_ptr,
    dbg_ptr,
    N, C, HW,
    num_groups,
    c_per_group,
    eps,
):
    # One program per group. Accumulates the group mean / rstd with scalar
    # loads (no tile reduction) and writes them for the elementwise kernel.
    g = tl.program_id(0)
    c0 = g * c_per_group

    s1 = 0.0
    s2 = 0.0
    for cc in range(0, c_per_group):
        ch = c0 + cc
        for k in range(0, HW):
            base = (N * C + ch) * HW + k
            v = tl.load(x_ptr + base).to(tl.float32)
            s1 += v
            s2 += v * v

    cnt = c_per_group * HW
    mean = s1 / cnt
    var = s2 / cnt - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    tl.store(mean_ptr + g, mean)
    tl.store(rstd_ptr + g, rstd)

    # debug probe: first 3 input values of this group
    if g < 3:
        tl.store(dbg_ptr + g * 5 + 0, tl.load(x_ptr + c0 * HW))
        tl.store(dbg_ptr + g * 5 + 1, tl.load(x_ptr + c0 * HW + 1))
        tl.store(dbg_ptr + g * 5 + 2, tl.load(x_ptr + c0 * HW + 2))
        tl.store(dbg_ptr + g * 5 + 3, mean)
        tl.store(dbg_ptr + g * 5 + 4, rstd)


@triton.jit
def _gn_apply_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    mean_ptr,
    rstd_ptr,
    out_ptr,
    N, C, HW,
    c_per_group,
):
    # Fixed grid of 256 programs looping tiles with tl.num_programs(0).
    # Purely elementwise: reads the precomputed group mean / rstd.
    pid = tl.program_id(0)
    NPROG = tl.num_programs(0)
    total = N * C * HW

    for i in range(pid, total, NPROG):
        c = i // HW
        h = i % HW
        gid = c // c_per_group

        mean = tl.load(mean_ptr + gid)
        rstd = tl.load(rstd_ptr + gid)

        v = tl.load(x_ptr + i).to(tl.float32)
        w = tl.load(weight_ptr + c).to(tl.float32)
        b = tl.load(bias_ptr + c).to(tl.float32)
        y = (v - mean) * rstd * w + b
        tl.store(out_ptr + i, y)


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
        mean = torch.empty(self.num_groups, dtype=torch.float32, device=x.device)
        rstd = torch.empty(self.num_groups, dtype=torch.float32, device=x.device)
        dbg = torch.zeros(15, dtype=torch.float32, device=x.device)

        _gn_stats_kernel[(self.num_groups,)](
            x, mean, rstd, dbg,
            N, C, HW,
            self.num_groups,
            c_per_group,
            eps,
            num_warps=1,
        )
        _gn_apply_kernel[(256,)](
            x, weight, bias, mean, rstd, out,
            N, C, HW,
            c_per_group,
            num_warps=4,
        )
        return out

    def forward(self, x):
        x = self._run_gn(x, self.group_norm1.weight, self.group_norm1.bias)
        x = self._run_gn(x, self.group_norm2.weight, self.group_norm2.bias)
        return x
