import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_cumprod_fused_kernel(X, OUT, Wt, Bs, C, HW, eps, BLOCK_HW: tl.constexpr):
    pid_n = tl.program_id(0)
    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW
    inv_hw = 1.0 / HW
    acc = tl.full((BLOCK_HW,), 1.0, dtype=X.dtype.element_ty)
    for c in range(C):
        base = X + (pid_n * C + c) * HW + offs
        vals = tl.load(base, mask=mask, other=0.0)
        ssum = tl.sum(tl.where(mask, vals, 0.0), 0)
        mean = ssum * inv_hw
        diff = tl.where(mask, vals - mean, 0.0)
        var = tl.sum(diff * diff, 0) * inv_hw
        rstd = 1.0 / tl.sqrt(var + eps)
        w_c = tl.load(Wt + c)
        b_c = tl.load(Bs + c)
        y = (vals - mean) * rstd * w_c + b_c
        y = tl.where(mask, y, 1.0)
        acc = acc * y
        obase = OUT + (pid_n * C + c) * HW + offs
        tl.store(obase, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        OUT = torch.empty_like(x)
        BLOCK_HW = triton.next_power_of_2(HW)
        _gn_cumprod_fused_kernel[(N,)](
            x, OUT, self.weight, self.bias, C, HW, self.eps,
            BLOCK_HW=BLOCK_HW,
        )
        return OUT
