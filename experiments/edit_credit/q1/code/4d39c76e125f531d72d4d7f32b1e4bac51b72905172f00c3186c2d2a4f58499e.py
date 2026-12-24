import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(X, mean_ptr, rstd_ptr,
                     C, H, W, CPG,
                     eps,
                     BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_g = tl.program_id(1)

    base = X + pid_b * C * H * W + pid_g * CPG * H * W
    total = CPG * H * W

    s1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for off in tl.range(0, total, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < total
        x = tl.load(base + idx, mask=mask, other=0.0)
        v = tl.log(x + 1.0)
        s1 += v
        s2 += v * v

    mean = tl.sum(s1) / total
    var = tl.sum(s2) / total - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    tl.store(mean_ptr + pid_b * CPG + pid_g, mean)
    tl.store(rstd_ptr + pid_b * CPG + pid_g, rstd)


@triton.jit
def _gn_apply_kernel(X, Y, mean_ptr, rstd_ptr,
                     C, H, W, CPG,
                     BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_g = tl.program_id(1)

    base = X + pid_b * C * H * W + pid_g * CPG * H * W
    ybase = Y + pid_b * C * H * W + pid_g * CPG * H * W
    total = CPG * H * W

    mean = tl.load(mean_ptr + pid_b * CPG + pid_g)
    rstd = tl.load(rstd_ptr + pid_b * CPG + pid_g)

    for off in tl.range(0, total, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < total
        x = tl.load(base + idx, mask=mask, other=0.0)
        v = tl.log(x + 1.0)
        y = (v - mean) * rstd
        tl.store(ybase + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        G = self.num_groups
        CPG = C // G
        eps = self.eps

        y = torch.empty_like(x)
        mean = torch.empty((B, G), device=x.device, dtype=torch.float32)
        rstd = torch.empty((B, G), device=x.device, dtype=torch.float32)

        BLOCK_SIZE = 1024
        _gn_stats_kernel[(B, G)](
            x, mean, rstd, C, H, W, CPG, eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        _gn_apply_kernel[(B, G)](
            x, y, mean, rstd, C, H, W, CPG,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
