import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_prod_channel_kernel(X_ptr, G_ptr, B_ptr, OUT_ptr, RM_ptr, RV_ptr,
                              M, C, HW, eps, AFFINE: tl.constexpr, TRACK: tl.constexpr,
                              momentum, BLOCK_SIZE: tl.constexpr):
    # program (c, b): mean/var over all M values of channel c (stride HW in NCHW),
    # then normalize and reduce the C-channel axis (dim=1) to a single product per
    # (b, c).  OUT[b, c, 0] = prod over the channel axis of the BN output.
    c = tl.program_id(0)
    b = tl.program_id(1)
    offs = tl.arange(0, BLOCK_SIZE)

    # ---- pass 1: mean and population variance over channel c (M = N*HW samples) ----
    s1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(0, tl.cdiv(M, BLOCK_SIZE)):
        cur = i * BLOCK_SIZE + offs
        m = cur < M
        p = X_ptr + (cur // HW) * (C * HW) + (c * HW + (cur % HW))
        v = tl.load(p, mask=m, other=0.0)
        s1 += v
        s2 += v * v
    mean = tl.sum(s1) / M
    var = tl.sum(s2) / M - mean * mean

    if TRACK:
        oldm = tl.load(RM_ptr + c)
        oldv = tl.load(RV_ptr + c)
        tl.store(RM_ptr + c, (1.0 - momentum) * oldm + momentum * mean)
        tl.store(RV_ptr + c, (1.0 - momentum) * oldv + momentum * var)

    inv_std = 1.0 / tl.sqrt(var + eps)
    if AFFINE:
        g = tl.load(G_ptr + c)
        bt = tl.load(B_ptr + c)
        scale = g * inv_std
        shift = -g * mean * inv_std + bt
    else:
        scale = inv_std
        shift = -mean * inv_std

    # ---- pass 2: product over the C-channel axis for this (b, c) ----
    base = X_ptr + b * (C * HW) + c * HW
    prod = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(0, tl.cdiv(HW, BLOCK_SIZE)):
        cur = i * BLOCK_SIZE + offs
        m = cur < HW
        v = tl.load(base + cur, mask=m, other=0.0)
        y = v * scale + shift
        prod = prod * y
    tl.store(OUT_ptr + b * C + c, tl.sum(prod))


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batchnorm2d = nn.BatchNorm2d(
            num_features, eps=eps, momentum=momentum, affine=affine, track_running_stats=track_running_stats
        )
        self._eps = eps
        self._num_features = num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bn = self.batchnorm2d
        N, C, H, W = x.shape
        HW = H * W
        M = N * HW

        if bn.training and bn.track_running_stats:
            RM = bn.running_mean
            RV = bn.running_var
        else:
            RM = x
            RV = x

        base = torch.empty(N, 1, H, W, device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 1024
        _bn2d_prod_channel_kernel[(C, N)](
            x, bn.weight, bn.bias, base, RM, RV,
            M, C, HW, self._eps, bn.affine, (bn.training and bn.track_running_stats),
            bn.momentum, BLOCK_SIZE=BLOCK_SIZE,
        )
        return base.to(x.dtype)
