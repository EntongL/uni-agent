import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(X, OUT, F2, K, BLOCK_SIZE: tl.constexpr):
    # X viewed as (M, 2*F2, K) with F2 = feature_dim//2; K = in_features.
    # out[i, j, k] = silu(X[i, 0, k]) * X[i, 1, k]  (nn.GLU(dim=1) on the feature dim)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    i = offs // (F2 * K)
    j = (offs // K) % F2
    k = offs % K
    a = tl.load(X + ((i * 2 + 0) * F2 + j) * K + k).to(tl.float32)
    b = tl.load(X + ((i * 2 + 1) * F2 + j) * K + k).to(tl.float32)
    sig = tl.sigmoid(a)
    res = (a * sig) * b
    tl.store(OUT + (i * F2 + j) * K + k, res.to(X.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        K = self.in_features
        M = x.shape[0]
        F = x.shape[1]
        F2 = F // 2
        out = torch.empty((M, 1, K), device=x.device, dtype=x.dtype)
        total = M * F2 * K
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _silu_glu_kernel[grid](x, out, F2, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
