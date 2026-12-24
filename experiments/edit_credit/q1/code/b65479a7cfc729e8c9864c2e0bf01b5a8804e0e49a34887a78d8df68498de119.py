import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(X, Out, M, N, K, eps, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    b = tl.program_id(0)
    # column index (n, k) within a column tile
    k_start = tl.program_id(1) * BLOCK_K
    kn = k_start + tl.arange(0, BLOCK_K)
    kn_mask = kn < K

    acc = tl.zeros((BLOCK_K,), dtype=X.dtype.element_ty)
    for j in range(0, M):
        offs = X + ((j * N + b) * K + kn)
        vals = tl.load(offs, mask=kn_mask, other=0.0)
        acc += tl.sum(tl.abs(vals))

    denom = acc + eps
    inv = 1.0 / denom

    for j in range(0, M):
        offs = X + ((j * N + b) * K + kn)
        vals = tl.load(offs, mask=kn_mask, other=0.0)
        res = vals * inv
        ooffs = Out + ((j * N + b) * K + kn)
        tl.store(ooffs, res, mask=kn_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        M = S
        N = B
        K = D
        out = torch.empty((M, N, K), device=x.device, dtype=x.dtype)
        eps = 1e-12
        BLOCK_K = 32
        grid = (N, triton.cdiv(K, BLOCK_K))
        _transpose_normalize_kernel[grid](x, out, M, N, K, eps, BLOCK_N=1, BLOCK_K=BLOCK_K)
        return out
