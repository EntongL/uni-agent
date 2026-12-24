import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_prod_kernel(X_ptr, G_ptr, B_ptr, OUT_ptr, RM_ptr, RV_ptr,
                      N, C, H, W, eps, AFFINE: tl.constexpr, TRACK: tl.constexpr,
                      momentum, BLOCK_SIZE: tl.constexpr):
    # program (c, w): compute BN over channel c (mean/var over N*H*W), normalize,
    # then for each (n) accumulate the product over the H (dim=1) spatial axis.
    c = tl.program_id(0)
    w = tl.program_id(1)
    offs = tl.arange(0, BLOCK_SIZE)

    # ---- pass 1: mean and population variance over all N*H*W values of channel c ----
    s1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(0, tl.cdiv(N * H * W, BLOCK_SIZE)):
        cur = i * BLOCK_SIZE + offs
        m = cur < (N * H * W)
        p = X_ptr + (cur // (H * W)) * (C * H * W) + (c * H * W + (cur % (H * W)))
        v = tl.load(p, mask=m, other=0.0)
        s1 += v
        s2 += v * v
    mean = tl.sum(s1) / (N * H * W)
    var = tl.sum(s2) / (N * H * W) - mean * mean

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

    # ---- pass 2: per (n) product over the H axis at fixed (c, w) ----
    for n in range(N):
        base = X_ptr + n * (C * H * W) + c * H * W + w
        prod = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for i in range(0, tl.cdiv(H, BLOCK_SIZE)):
            cur = i * BLOCK_SIZE + offs
            m = cur < H
            v = tl.load(base + cur, mask=m, other=0.0)
            y = v * scale + shift
            prod = prod * y
        tl.store(OUT_ptr + n * (C * H * W) + c * H * W + w, tl.sum(prod))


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

        if bn.training and bn.track_running_stats:
            RM = bn.running_mean
            RV = bn.running_var
        else:
            RM = x2
            RV = x2

        base = torch.empty(N, C, 1, W, device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 128
        _bn2d_prod_kernel[(C, W)](
            x2, bn.weight, bn.bias, base, RM, RV,
            N, C, H, W, self._eps, bn.affine, (bn.training and bn.track_running_stats),
            bn.momentum, BLOCK_SIZE=BLOCK_SIZE,
        )
        out = base.expand(N, C, H, W)
        return out.to(x.dtype)
