import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn2d_fwd_kernel(
    X, W, B, M, Y,
    M_TOT, N, H, Wd,
    BLOCK_M: tl.constexpr,
):
    # Each program handles one channel n over the full M = N*H*W reduction.
    n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M_TOT
    base = n * M_TOT + offs_m
    x = tl.load(X + base, mask=mask_m, other=0.0).to(tl.float64)
    x = tl.where(mask_m, x, 0.0)
    mean = tl.sum(x) / M_TOT
    xc = tl.where(mask_m, x - mean, 0.0)
    var = tl.sum(xc * xc) / M_TOT
    rstd = tl.math.rsqrt(var + 1e-5)
    w = tl.load(W + n)
    b = tl.load(B + n)
    y = (xc * rstd * w + b).to(X.dtype.element_ty)
    tl.store(Y + base, y, mask=mask_m)


@triton.jit
def _gn_fwd_kernel(
    Y, OUT,
    N, H, Wd, G,
    BLOCK_M: tl.constexpr,
):
    # Each program handles one group g.  group g covers channels [g*C, (g+1)*C).
    g = tl.program_id(0)
    C = N // G
    M_TOT = C * H * Wd
    base0 = g * C * M_TOT
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M_TOT
    idx = base0 + offs_m
    y = tl.load(Y + idx, mask=mask_m, other=0.0).to(tl.float64)
    y = tl.where(mask_m, y, 0.0)
    mean = tl.sum(y) / M_TOT
    yc = tl.where(mask_m, y - mean, 0.0)
    var = tl.sum(yc * yc) / M_TOT
    rstd = tl.math.rsqrt(var + 1e-5)
    out = (yc * rstd).to(Y.dtype.element_ty)
    tl.store(OUT + idx, out, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.num_features = num_features
        self.num_groups = num_groups
        self._bn = None
        self._bn_built = False

    def _ensure_bn(self, x):
        if not self._bn_built:
            self._bn = nn.BatchNorm2d(self.num_features)
            self._bn_built = True
        return self._bn

    def forward(self, x):
        bn = self._ensure_bn(x)
        B, C, H, Wd = x.shape
        dev = x.device
        dtype = x.dtype
        M_TOT = C * H * Wd

        w = bn.weight.to(dtype)
        b = bn.bias.to(dtype)
        running_mean = bn.running_mean.to(dtype)
        running_var = bn.running_var.to(dtype)

        Y = torch.empty_like(x)
        BN_Y = torch.empty_like(x)

        # 1) BN2d forward (training): per-channel stats over (N, H, W).
        if M_TOT > 8192:
            BLOCK_M = 16384
        else:
            BLOCK_M = triton.next_power_of_2(M_TOT)
        _bn2d_fwd_kernel[(C,)](
            x, w, b, M_TOT, Y, M_TOT, C, H, Wd, BLOCK_M=BLOCK_M
        )

        # 2) GroupNorm (no affine): per-group stats over (C/G, H, W).
        _gn_fwd_kernel[(self.num_groups,)](
            Y, BN_Y, C, H, Wd, self.num_groups, BLOCK_M=BLOCK_M
        )

        # 3) Update running statistics in place to mirror training BN2d.
        eps = bn.eps
        momentum = bn.momentum
        if bn.training:
            batch_stats = F.batch_norm_stats(x, momentum, eps)
            running_mean.mul_(1.0 - momentum).add_(batch_stats[0], alpha=momentum)
            running_var.mul_(1.0 - momentum).add_(batch_stats[1], alpha=momentum)

        return BN_Y
