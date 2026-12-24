import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fwd(x_ptr, y_ptr, C, B, S, eps,
            NG: tl.constexpr, Sp: tl.constexpr):
    # 1-D launch over a fixed, small number of programs (NG). Each program
    # sequentially normalizes every (b, c) group. All index math is int32
    # (total elements < 2**31 for this shape); each group is reduced in one
    # fused pass (E[x] and E[x*x]) then written back, tiled in Sp.
    offs = tl.arange(0, Sp)
    for g in tl.range(tl.program_id(0) * NG, B * C, NG):
        b = g // C
        c = g - b * C
        base = g * S
        hi = base + S
        acc = tl.zeros((Sp,), tl.float32)
        accsq = tl.zeros((Sp,), tl.float32)
        for s in range(0, S, Sp):
            idx = base + s + offs
            mask = idx < hi
            xv = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            acc += xv
            accsq += xv * xv
        mean = tl.sum(acc) / S
        var = tl.sum(accsq) / S - mean * mean
        rstd = 1.0 / tl.sqrt(var + eps)
        for s in range(0, S, Sp):
            idx = base + s + offs
            mask = idx < hi
            xv = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            yv = (xv - mean) * rstd
            tl.store(y_ptr + idx, yv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.group_norm = nn.GroupNorm(
            num_groups=num_features, num_channels=num_features, eps=eps, affine=affine
        )
        self.affine = affine
        self.eps = float(eps)
        self.C = num_features

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        S = H * W
        eps = self.eps
        flat = x.reshape(-1)
        y = torch.empty_like(x)
        yf = y.reshape(-1)
        NG = 16
        _gn_fwd[(NG,)](flat, yf, C, B, S, eps, NG=NG, Sp=1024, num_warps=4)
        if not self.affine:
            return y
        g = self.group_norm.weight
        b = self.group_norm.bias
        y4 = y.reshape(B, C, H, W)
        return (y4 * g[None, :, None, None] + b[None, :, None, None]).contiguous()
