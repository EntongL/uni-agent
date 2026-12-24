import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_isinf_kernel(X, OUT,
                      M, K,  # M rows, K = half width (output cols)
                      BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    row0 = tl.program_id(0) * BLOCK_M
    col0 = tl.program_id(1) * BLOCK_K
    rm = row0 + tl.arange(0, BLOCK_M)
    rk = col0 + tl.arange(0, BLOCK_K)

    x_ptrs_base = X + (rm[:, None] * (2 * K)) + rk[None, :]
    a_ptrs = x_ptrs_base
    b_ptrs = x_ptrs_base + K

    a_mask = (rm[:, None] < M)
    a = tl.load(a_ptrs, mask=a_mask)
    b = tl.load(b_ptrs, mask=a_mask)

    y = a * tl.sigmoid(b)
    isinf = tl.isinf(y)
    out_ptrs = OUT + rm[:, None] * K + rk[None, :]
    tl.store(out_ptrs, isinf, mask=a_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, D = x.shape
        K = D // 2
        out = torch.empty((M, K), device=x.device, dtype=torch.bool)
        BLOCK_M = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_K))
        _glu_isinf_kernel[grid](x, out, M, K,
                                BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out
