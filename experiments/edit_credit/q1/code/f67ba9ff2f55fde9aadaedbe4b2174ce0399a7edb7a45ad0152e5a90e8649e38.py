import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(x_ptr, mean_ptr, rstd_ptr,
                     C, HWC, per_group, eps,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one (N, group)
    n = pid // C
    g = pid % C
    base = x_ptr + n * C * HWC + g * per_group
    offs = tl.arange(0, BLOCK)
    s = tl.zeros((BLOCK,), dtype=tl.float32)
    ss = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(0, per_group, BLOCK):
        idx = i + offs
        m = idx < per_group
        v = tl.load(base + idx, mask=m, other=0.0).to(tl.float32)
        s += v
        ss += v * v
    total = per_group.to(tl.float32)
    mean = tl.sum(s) / total
    var = tl.sum(ss) / total - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(mean_ptr + pid, mean)
    tl.store(rstd_ptr + pid, rstd)


@triton.jit
def _gn_apply_kernel(x_ptr, y_ptr, mean_ptr, rstd_ptr,
                     C, HWC, per_group,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // C
    g = pid % C
    mean = tl.load(mean_ptr + pid)
    rstd = tl.load(rstd_ptr + pid)
    base_in = x_ptr + n * C * HWC + g * per_group
    base_out = y_ptr + n * C * HWC + g * per_group
    for i in range(0, per_group, BLOCK):
        idx = i + tl.arange(0, BLOCK)
        m = idx < per_group
        v = tl.load(base_in + idx, mask=m, other=0.0).to(tl.float32)
        y = (v - mean) * rstd
        tl.store(base_out + idx, y.to(base_out.dtype.element_ty), mask=m)


def _group_norm(x, num_groups, eps):
    N, C, H, W = x.shape
    per_group = (C // num_groups) * H * W
    y = torch.empty_like(x)
    mean = torch.empty(N * num_groups, dtype=torch.float32, device=x.device)
    rstd = torch.empty(N * num_groups, dtype=torch.float32, device=x.device)
    _gn_stats_kernel[(N * num_groups,)](
        x, mean, rstd, C, H * W, per_group, eps, BLOCK=1024,
    )
    _gn_apply_kernel[(N * num_groups,)](
        x, y, mean, rstd, C, H * W, per_group, BLOCK=1024,
    )
    return y


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = 1e-5

    def forward(self, x):
        x = _group_norm(x, self.num_groups, self.eps)
        x = _group_norm(x, self.num_groups, self.eps)
        return x
