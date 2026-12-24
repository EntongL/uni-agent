import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused AdaptiveAvgPool2d(1,1) + per-batch matmul in a single Triton launch.
#
#   X : [B, C, H, W] contiguous, strides (C*SP, SP, W, 1), SP = H*W.
#   O : [B, C, C] contiguous, strides (C*C, C, 1).
#
# For one (b, m) program:
#   row[m, k] = mean over the SP spatial window of X[b, m, k, :]      (pool)
#   out[n]    = sum_k row[m, k] * P[b, k, n]                          (matmul)
# where P[b, k, n] = mean over the SP spatial window of X[b, k, n, :].
#
# Every tl.sum is a 1-D reduction over a 2-D block (no 3-D reductions).  The
# GEMM is an in-register product-sum over k (no tl.dot), so the kernel only
# ever builds 2-D tensors.  No host-side matmul is used.
@triton.jit
def _fused_pool_matmul_kernel(X, O, SP, W, C,
                              BLOCK_C: tl.constexpr, BLOCK_S: tl.constexpr):
    pid = tl.program_id(0)
    Cc = C.to(tl.int64)
    b = pid // Cc
    m = pid % Cc
    inv_sp = 1.0 / SP

    offs_k = tl.arange(0, BLOCK_C)   # (BLOCK_C,) k / row index
    offs_n = tl.arange(0, BLOCK_C)   # (BLOCK_C,) n / col index
    offs_s = tl.arange(0, BLOCK_S)   # (BLOCK_S,) spatial tile

    acc = tl.zeros((BLOCK_C, BLOCK_C), dtype=tl.float32)   # (k, n) accumulator
    for s0 in range(0, SP, BLOCK_S):
        s = s0 + offs_s                    # (BLOCK_S,) spatial indices in [0, SP)
        w = s % W
        h = s // W
        # row[m, k] tile: X[b, m, k, s] -> (k, s), reduce over spatial (axis=1)
        rbase = b * Cc * SP + m * SP + offs_k[:, None] * W + w[None, :]
        rsum = tl.sum(tl.load(X + rbase).to(tl.float32), axis=1) * inv_sp   # (k,)
        # P[b, k, n] tile: X[b, k, n, s] -> (k, s), reduce over spatial (axis=1)
        pbase = b * Cc * SP + offs_k[:, None] * SP + offs_n[None, :] * SP \
                + h[None, :] * W + w[None, :]
        Pn = tl.sum(tl.load(X + pbase).to(tl.float32), axis=1) * inv_sp     # (k,)
        # out[m, n] = sum_k row[m, k] * P[b, k, n]  (accumulate per spatial tile)
        acc += tl.sum(rsum[:, None] * Pn[None, :], axis=0)                   # (n,)

    tl.store(O + (b * Cc + m) * Cc + offs_n, acc.to(O.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        if isinstance(output_size, (tuple, list)):
            self.oh = int(output_size[0])
            self.ow = int(output_size[1])
        else:
            self.oh = int(output_size)
            self.ow = self.oh

    def forward(self, x):
        B, C, H, W = x.shape
        dev = x.device
        dtype = x.dtype

        if self.oh == 1 and self.ow == 1 and C % 16 == 0:
            SP = H * W
            O = torch.empty((B, C, C), device=dev, dtype=dtype)
            _fused_pool_matmul_kernel[(B * C,)](x, O, SP, W, C,
                                                BLOCK_C=16, BLOCK_S=16)
            return O.view(B, C, 1, 1)

        # generic (non-1x1 / odd C) fallback
        x = torch.nn.functional.adaptive_avg_pool2d(x, (self.oh, self.ow))
        return torch.matmul(x, x)
