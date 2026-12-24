import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _m1_tile(x_ptr, B, K, H, W, Ht, Wt, Kf, sc, TILE: tl.constexpr):
    pid = tl.program_id(0)
    j0 = pid % Wt
    i0 = (pid // Wt) % Ht
    b = pid // (Wt * Ht)
    ii = tl.arange(0, TILE)
    jj = tl.arange(0, TILE)
    base = x_ptr + b * (K * H * W)
    rmask = ii[:, None] < H
    cmask = jj[None, :] < W
    mask2d = rmask & cmask
    offh = ii[:, None] * W + jj[None, :]
    acc = tl.zeros((TILE, TILE), dtype=x_ptr.dtype.element_ty)
    for f in range(K):
        acc += tl.load(base + f * (H * W) + offh, mask=mask2d, other=0.0)
    acc = (acc * Kf) * sc
    outp = b * (H * W) + i0 * (TILE * W) + ii[:, None] * W + j0 * TILE + jj[None, :]
    tl.store(x_ptr + outp, acc, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.scalar_tensor = torch.scalar_tensor(1.0)

    def forward(self, x):
        B, K, H, W = x.shape
        sc = float(self.scalar_tensor)
        Kf = x.dtype.type(1.0 / K)
        Ht = triton.cdiv(H, 32)
        Wt = triton.cdiv(W, 32)
        _m1_tile[(B * Ht * Wt,)](x, B, K, H, W, Ht, Wt, Kf, sc, TILE=32)
        return x[:, 0:1, :, :]
