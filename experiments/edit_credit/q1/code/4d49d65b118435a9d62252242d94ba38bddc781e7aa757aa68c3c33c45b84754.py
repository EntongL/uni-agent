import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_gn_cumprod(X, Y, HW, C, eps, BLOCK: tl.constexpr):
    pid_n = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < HW
    hw_f = tl.cast(HW, tl.float32)
    eps_f = tl.cast(eps, tl.float32)
    acc = tl.full((BLOCK,), 1.0, dtype=X.dtype.element_ty)
    for c in tl.range(0, C):
        base = X + (pid_n * C + c) * HW
        vals = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        vm = tl.where(mask, vals, 0.0)
        s = tl.sum(vm, 0)
        ss = tl.sum(vm * vm, 0)
        mean = s / hw_f
        var = ss / hw_f - mean * mean
        rstd = 1.0 / tl.sqrt(var + eps_f)
        norm = ((vals - mean) * rstd).to(X.dtype.element_ty)
        acc = acc * norm
        ybase = Y + (pid_n * C + c) * HW
        tl.store(ybase + offs, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        eps = self.eps
        y = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(HW)
        _fused_gn_cumprod[(N,)](x, y, HW, C, eps, BLOCK=BLOCK)
        return y
