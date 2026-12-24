import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(X, Out, B, S, K, eps, BLOCK_K: tl.constexpr):
    # grid axis 0 -> b in [0,B), axis 1 -> k-tile
    b = tl.program_id(0)
    k_start = tl.program_id(1) * BLOCK_K
    kn = k_start + tl.arange(0, BLOCK_K)
    kn_mask = kn < K

    acc = tl.zeros((BLOCK_K,), dtype=X.dtype.element_ty)
    for j in range(0, S):
        offs = X + ((b * S + j) * K + kn)
        vals = tl.load(offs, mask=kn_mask, other=0.0)
        acc += tl.abs(vals)

    denom = acc + eps
    inv = 1.0 / denom

    for j in range(0, S):
        offs = X + ((b * S + j) * K + kn)
        vals = tl.load(offs, mask=kn_mask, other=0.0)
        res = vals * inv
        # out[j][b][k]
        ooffs = Out + ((j * B + b) * K + kn)
        tl.store(ooffs, res, mask=kn_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        K = D
        out = torch.empty((S, B, K), device=x.device, dtype=x.dtype)
        eps = 1e-12
        BLOCK_K = 32
        grid = (B, triton.cdiv(K, BLOCK_K))
        _transpose_normalize_kernel[grid](x, out, B, S, K, eps, BLOCK_K=BLOCK_K)
        return out
