import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Stage 1: Pooled output  P[b, k, n] = mean over the H*W spatial window of X[b,k,n,:].
#
#   X : [B, C, H, W] contiguous, strides (C*SP, SP, W, 1), SP = H*W.
#   P : [B, C, C] contiguous, strides (C*C, C, 1).
#
# One program handles one (b, m) pair.  For each 16-wide chunk of output
# channels n the program loads the [SP, 16] block X[b, m:m+16, :, :] and reduces
# over the spatial axis (axis=0) with a 1-D tl.sum.  No 3-D tensors and no
# tl.dot are used in this kernel.
# ---------------------------------------------------------------------------
@triton.jit
def _pooled_kernel(X, P, SP, W, C,
                   BLOCK_C: tl.constexpr, BLOCK_S: tl.constexpr):
    pid = tl.program_id(0)
    Cc = C.to(tl.int64)
    b = pid // Cc
    m = pid % Cc
    inv_sp = 1.0 / SP

    offs_m = tl.arange(0, BLOCK_C)   # (BLOCK_C,) channel tile
    offs_s = tl.arange(0, BLOCK_S)   # (BLOCK_S,) spatial tile

    for m0 in range(0, C, BLOCK_C):
        # base offset of X[b, m0, s, 0] (int64 to stay in range)
        base = b * Cc * SP + (m0 + offs_m) * SP  # (BLOCK_C,)
        for s0 in range(0, SP, BLOCK_S):
            s = s0 + offs_s                    # (BLOCK_S,) spatial index
            w = s % W
            h = s // W
            # X[b, m0+m, s, 0] -> [s, m] tile of shape (BLOCK_S, BLOCK_C)
            idx = base[None, :] + h[:, None] * W + w[:, None]
            val = tl.load(X + idx).to(tl.float32)        # (BLOCK_S, BLOCK_C)
            p = tl.sum(val, axis=0) * inv_sp             # (BLOCK_C,) mean over spatial
            tl.store(P + b * Cc * Cc + (m0 + offs_m) * Cc + (m0 + offs_m), p)


# ---------------------------------------------------------------------------
# Stage 2: per-batch GEMM  O[b, m, n] = sum_k P[b, m, k] * P[b, k, n].
#
#   P : [B, C, C] contiguous.  O : [B, C, C] contiguous.
#
# One program computes a [BLOCK_M, BLOCK_N] tile of one batch's [C, C] product.
# K is the inner (reduction) dimension and is walked in BLOCK_K tiles.  Both
# tl.dot operands are real tensors (not pointers).
# ---------------------------------------------------------------------------
@triton.jit
def _gemm_kernel(P, O, C,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)
    Cc = C.to(tl.int64)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # P[b, m, k] tile -> (BLOCK_M, BLOCK_K);  P[b, k, n] tile -> (BLOCK_K, BLOCK_N)
    a_ptr = P + b * Cc * Cc + offs_m[:, None] * Cc + offs_k[None, :]
    b_ptr = P + b * Cc * Cc + offs_k[:, None] * Cc + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, C, BLOCK_K):
        a = tl.load(a_ptr)                                   # (BLOCK_M, BLOCK_K)
        bt = tl.load(b_ptr)                                  # (BLOCK_K, BLOCK_N)
        acc = tl.dot(a, bt, acc)
        a_ptr += BLOCK_K
        b_ptr += BLOCK_K * Cc

    out_ptr = O + b * Cc * Cc + offs_m[:, None] * Cc + offs_n[None, :]
    tl.store(out_ptr, acc.to(O.dtype.element_ty))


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

        # Canonical fast path: AdaptiveAvgPool2d(1,1) then per-batch matmul.
        if self.oh == 1 and self.ow == 1 and C % 16 == 0:
            SP = H * W
            P = torch.empty((B, C, C), device=dev, dtype=dtype)
            O = torch.empty((B, C, C), device=dev, dtype=dtype)
            _pooled_kernel[(B * C,)](x, P, SP, W, C, BLOCK_C=16, BLOCK_S=16)
            BM, BN, BK = 64, 64, 32
            _gemm_kernel[(C // BM, C // BN, B)](P, O, C,
                                                BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
            return O.view(B, C, 1, 1)

        # Generic fallback for non-1x1 targets or channel counts not divisible by 16.
        x = torch.nn.functional.adaptive_avg_pool2d(x, (self.oh, self.ow))
        return torch.matmul(x, x)
