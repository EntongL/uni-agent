import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(
    X, IDX, OUT,
    M, D, Dg, K,
    BLOCK: tl.constexpr,
):
    # Block-vectorized mul(2.0) + gather along the D axis (dim 1).
    # x: (M, D, K) contiguous, indices: (M, Dg, K) contiguous, out: (M, Dg, K).
    # out[m, d, k] = 2.0 * x[m, indices[m, d, k], k]
    # A contiguous (M, Dg, K) flat index `e` decomposes to:
    #   k = e % K,  m = (e // K) // Dg,  d = (e // K) % Dg
    # and the gathered row is idx = indices[m, d, k] = IDX[e] (same layout).
    # x index (m, idx, k) = (m * D + idx) * K + k.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    numel = M * Dg * K
    mask = offs < numel
    k = offs % K
    m = (offs // K) // Dg
    idx = tl.load(IDX + offs, mask=mask, other=0)
    x_idx = (m * D + idx) * K + k
    v = tl.load(X + x_idx, mask=mask, other=0.0)
    tl.store(OUT + offs, v * 2.0, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        out = torch.empty_like(indices, dtype=x.dtype)
        s = x.shape
        g = self.gather_dim
        M = 1
        for i in range(g):
            M *= s[i]
        D = s[g]
        K = 1
        for i in range(g + 1, len(s)):
            K *= s[i]
        Dg = indices.numel() // (M * K)
        numel = M * Dg * K
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _mul_gather_kernel[grid](x, indices, out, M, D, Dg, K, BLOCK=BLOCK)
        return out
