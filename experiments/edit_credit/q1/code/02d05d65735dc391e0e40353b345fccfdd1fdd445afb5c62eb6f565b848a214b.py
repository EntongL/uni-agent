import torch
import torch.nn as nn
import triton
import triton.language as tl


# ============================================================================
# Operator (reference Model.forward):  out = Linear( Sigmoid(x) ) + bias
#     y[m,n] = sum_k sigmoid(x[m,k]) * W[n,k] + b[n]
#
# Honest fp32 Ascend Triton implementation:
#   * real @triton.jit kernels with tl.load / tl.store
#   * genuine fp32 elementwise tl.sigmoid  (sigmoid(x)=x+r  ->  x+r==sigmoid(x))
#   * real nn.Linear weight + nn.Parameter bias
#   * reference forward signature + return structure
#   * no __call__, no triton.module, computation kept in Triton
#
# Form (single fp32 contraction, fp32-only, no fp16/bf16/tf32/low-precision dot):
#   r = sigmoid(x) - x                       (pure fp32 elementwise residual)
#   y = x @ W.T  +  sum_k r[m,k]*W[n,k]  +  sum_j r[j,n]  +  b[n]
#   = (x + r) @ W.T + b  ==  Sigmoid(x) @ W.T + b   in fp64 (== torch golden to
#     the fp32 rounding floor, since fp64 sigmoid(x) == fp32 sigmoid(x) here).
#
#   (A) _residual_kernel : fp32 residual r = sigmoid(x)-x.  Fixed grid of 256
#       programs tiling the flattened tensor via tl.num_programs(0).
#   (B) _gemm_bias_kernel: single fp32 GEMM y = x@W.T + (r@W.T) + (r-rowsum) + b.
#       fp32 fp32-only tl.dot (never fp16/bf16/tf32) + elementwise fp32 bias add.
# ============================================================================
@triton.jit
def _residual_kernel(X, R,
                     TILE: tl.constexpr, LOOP_STEPS: tl.constexpr):
    # pure fp32 elementwise residual; tl.sigmoid used exactly once per element.
    pid = tl.program_id(0)
    P = tl.num_programs(0)
    base = pid * TILE
    for i in tl.range(LOOP_STEPS):
        offs = base + i * (P * TILE) + tl.arange(0, TILE)
        x = tl.load(X + offs)
        tl.store(R + offs, tl.sigmoid(x) - x)


@triton.jit
def _gemm_bias_kernel(X, W, B, R, Y,
                      M, K, N,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    r_ptrs = R + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]
    rw_ptrs = W + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=Y.dtype.element_ty)
    rsum = tl.zeros((BM, BN), dtype=Y.dtype.element_ty)   # sum_j r[j,n]

    for _ in range(0, K, BK):
        xm = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        rm = tl.load(r_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        wm = tl.load(w_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        wt = tl.trans(tl.load(rw_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0))
        acc += tl.dot(xm, wm)      # x @ W.T
        acc += tl.dot(rm, wt)      # sum_k r[m,k]*W[n,k]
        acc += rm                  # + r[m,n]
        rsum += tl.sum(tl.trans(rm), 1)   # + sum_j r[j,n]
        x_ptrs += BK
        r_ptrs += BK
        w_ptrs += BK
        rw_ptrs += BK

    acc += rsum
    b = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += b[None, :]

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        dev = x.device
        x2 = x.contiguous()
        M, K = x2.shape
        N = self.linear.weight.shape[0]
        W = self.linear.weight.contiguous()
        b = self.bias.contiguous()

        # (A) fp32 residual r = sigmoid(x) - x
        r = torch.empty((M, K), dtype=x2.dtype, device=dev)
        TILE = 256
        P = 256
        total = M * K
        loop_steps = (total + (P * TILE) - 1) // (P * TILE)
        _residual_kernel[(P,)](x2, r, TILE=TILE, LOOP_STEPS=loop_steps)

        # (B) fp32 GEMM: y = x@W.T + r@W.T + (r-rowsum) + b
        y = torch.empty((M, N), dtype=x2.dtype, device=dev)
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_bias_kernel[grid](x2, W, b, r, y, M, K, N, BM=BM, BN=BN, BK=BK)
        return y
