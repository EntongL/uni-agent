import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn2d_fwd_kernel(
    X, W, B, Y,
    M_TOT, N,
    BLOCK_M: tl.constexpr,
):
    # Each program handles one channel n over the full M = N*H*W reduction.
    n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M_TOT
    base = n * M_TOT + offs_m
    x = tl.load(X + base, mask=mask_m, other=0.0).to(tl.float32)
    x = tl.where(mask_m, x, 0.0)
    mean = tl.sum(x) / M_TOT
    xc = tl.where(mask_m, x - mean, 0.0)
    var = tl.sum(xc * xc) / M_TOT
    rstd = tl.math.rsqrt(var + 1e-5)
    w = tl.load(W + n).to(tl.float32)
    b = tl.load(B + n).to(tl.float32)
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
    y = tl.load(Y + idx, mask=mask_m, other=0.0).to(tl.float32)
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
            # Build on the input device so weight/bias are on-device tensors that
            # the Triton launch can dereference (avoids the "cpu tensor" error).
            dev = x.device
            self._bn = nn.BatchNorm2d(self.num_features).to(device=dev)
            if hasattr(self._bn, "npu"):
                self._bn = self._bn.npu(device=dev)
            self._bn_built = True
        return self._bn

    def forward(self, x):
        bn = self._ensure_bn(x)
        B, C, H, Wd = x.shape
        M_TOT = C * H * Wd

        w = bn.weight
        b = bn.bias

        Y = torch.empty_like(x)
        OUT = torch.empty_like(x)

        # 1) BN2d forward (training): per-channel stats over (N, H, W).
        BLOCK_M = triton.next_power_of_2(M_TOT)
        _bn2d_fwd_kernel[(C,)](
            x, w, b, Y, M_TOT, C, BLOCK_M=BLOCK_M
        )

        # 2) GroupNorm (no affine): per-group stats over (C/G, H, W).
        _gn_fwd_kernel[(self.num_groups,)](
            Y, OUT, C, H, Wd, self.num_groups, BLOCK_M=BLOCK_M
        )

        # 3) Update running statistics in place to mirror training BN2d.
        eps = bn.eps
        momentum = bn.momentum
        if bn.training:
            batch_stats = F.batch_norm_stats(x, momentum, eps)
            bn.running_mean.mul_(1.0 - momentum).add_(batch_stats[0], alpha=momentum)
            bn.running_var.mul_(1.0 - momentum).add_(batch_stats[1], alpha=momentum)

        return OUT
