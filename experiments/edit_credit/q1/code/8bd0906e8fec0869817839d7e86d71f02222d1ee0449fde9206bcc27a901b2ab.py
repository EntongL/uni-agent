import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fwd(x_ptr, y_ptr, S, eps, Sp: tl.constexpr):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * S
    hi = (pid + 1).to(tl.int64) * S
    offs = tl.arange(0, Sp)

    m = tl.zeros((Sp,), tl.float32)
    for s in range(0, S, Sp):
        idx = base + s + offs
        mask = idx < hi
        xv = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        m += xv
    mean = tl.sum(m) / S

    dev2 = tl.zeros((Sp,), tl.float32)
    for s in range(0, S, Sp):
        idx = base + s + offs
        mask = idx < hi
        xv = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        dv = xv - mean
        dev2 += dv * dv
    var = tl.sum(dev2) / S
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
        Sp = 1024
        _gn_fwd[(B * C,)](flat, y.reshape(-1), S, eps, Sp=Sp, num_warps=4)

        if not self.affine:
            return y

        # Affine: per-channel weight/bias broadcast over (N,H,W).
        g = self.group_norm.weight
        b = self.group_norm.bias
        y4 = y.reshape(B, C, H, W)
        return y4 * g[None, :, None, None] + b[None, :, None, None]
