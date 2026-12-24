import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(X, W, B, mean, rstd,
                     C, inv_hw,
                     eps,
                     CPG: tl.constexpr,
                     HW: tl.constexpr,
                     BLOCK: tl.constexpr):
    # grid = (256,), loop over channels
    pid = tl.program_id(0)
    npid = tl.num_programs(0)
    one = tl.arange(0, 1)
    for c in range(pid, C, npid):
        g = c // CPG
        base = c * HW
        offs = tl.arange(0, BLOCK)
        sum_val = 0.0
        sum_sq = 0.0
        for start in range(0, HW, BLOCK):
            idx = start + offs
            mask = idx < HW
            x = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
            x = tl.maximum(x, 0.0)
            sum_val += tl.sum(x)
            sum_sq += tl.sum(x * x)
        mu = sum_val * inv_hw
        var = sum_sq * inv_hw - mu * mu
        rstd = 1.0 / tl.sqrt(var + eps)
        # tl.store requires a value tensor whose shape matches the pointer
        # shape, so reduce each scalar to a 1-element tensor before storing.
        mu_t = tl.reduce(tl.full([1], mu, tl.float32), 0, tl.maximum)
        rstd_t = tl.reduce(tl.full([1], rstd, tl.float32), 0, tl.maximum)
        tl.store(mean + g + one, mu_t)
        tl.store(rstd + g + one, rstd_t)


@triton.jit
def _gn_apply_kernel(X, W, B, mean, rstd, Y,
                     C,
                     CPG: tl.constexpr,
                     HW: tl.constexpr,
                     BLOCK: tl.constexpr):
    # grid = (256,)
    pid = tl.program_id(0)
    npid = tl.num_programs(0)
    base = pid * BLOCK
    for start in range(base, C * HW, npid * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < C * HW
        c = idx // HW
        g = c // CPG
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        x = tl.maximum(x, 0.0)
        mu = tl.load(mean + g, mask=mask, other=0.0)
        rstd = tl.load(rstd + g, mask=mask, other=0.0)
        w = tl.load(W + c, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(B + c, mask=mask, other=0.0).to(tl.float32)
        y = (x - mu) * rstd * w + b
        tl.store(Y + idx, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_groups, num_channels, eps, affine):
        super().__init__()
        self.group_norm = nn.GroupNorm(
            num_groups=num_groups,
            num_channels=num_channels,
            eps=eps,
            affine=affine,
        )

    def forward(self, x):
        C = int(x.shape[1])
        H = int(x.shape[2])
        W = int(x.shape[3])
        G = self.group_norm.num_groups
        CPG = C // G
        HW = H * W
        inv_hw = 1.0 / HW
        eps = self.group_norm.eps

        x = x.contiguous()
        y = torch.empty_like(x)

        mean = torch.empty(G, dtype=torch.float32, device=x.device)
        rstd = torch.empty(G, dtype=torch.float32, device=x.device)
        w = self.group_norm.weight
        b = self.group_norm.bias

        BLOCK = 1024
        _gn_stats_kernel[(256,)](
            x, w, b, mean, rstd,
            C, inv_hw, eps,
            CPG=CPG, HW=HW, BLOCK=BLOCK,
        )
        _gn_apply_kernel[(256,)](
            x, w, b, mean, rstd, y,
            C,
            CPG=CPG, HW=HW, BLOCK=BLOCK,
        )
        return y
