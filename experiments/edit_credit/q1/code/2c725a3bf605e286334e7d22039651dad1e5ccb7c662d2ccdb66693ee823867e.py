import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_prod_kernel(X_ptr, G_ptr, B_ptr, OUT_ptr, RM_ptr, RV_ptr,
                      N, C, HW, eps, AFFINE: tl.constexpr, TRACK: tl.constexpr,
                      momentum, BLOCK_SIZE: tl.constexpr):
    # program (c, b): mean/var over all N*HW values of channel c, normalize, then
    # reduce the contiguous HW (dim=2 H x dim=3 W) axis to a single product per (b, c).
    c = tl.program_id(0)
    b = tl.program_id(1)
    offs = tl.arange(0, BLOCK_SIZE)

    # ---- pass 1: mean and population variance over the whole channel c ----
    s1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(0, tl.cdiv(N * HW, BLOCK_SIZE)):
        cur = i * BLOCK_SIZE + offs
        m = cur < (N * HW)
        p = X_ptr + (cur // HW) * (C * HW) + (c * HW + (cur % HW))
        v = tl.load(p, mask=m, other=0.0)
        s1 += v
        s2 += v * v
    mean = tl.sum(s1) / (N * HW)
    var = tl.sum(s2) / (N * HW) - mean * mean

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

    # ---- pass 2: product over the HW axis for this (b, c) ----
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
        x2 = x.contiguous()
        N, C, H, W = x2.shape
        HW = H * W

        if bn.training and bn.track_running_stats:
            RM = bn.running_mean
            RV = bn.running_var
        else:
            RM = x2
            RV = x2

        out = torch.empty(N, C, 1, device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 1024
        _bn2d_prod_kernel[(C, N)](
            x2, bn.weight, bn.bias, out, RM, RV,
            N, C, HW, self._eps, bn.affine, (bn.training and bn.track_running_stats),
            bn.momentum, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.to(x.dtype)
