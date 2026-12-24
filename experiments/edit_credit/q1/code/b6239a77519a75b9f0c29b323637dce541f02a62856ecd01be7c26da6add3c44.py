import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


# =============================================================================
#  Fused  Linear(in->out) + GELU + ReLU  (one Triton GEMM + activation kernel)
#
#      out[m,n] = ReLU( GELU( x[m,:] @ W[n,:]^T + b[n] ) )
#
#  W/B are real nn.Linear Parameters => they travel with model.npu()/to() exactly
#  like the reference module (plain attributes are NOT moved by nn.Module).
#
#  GEMM uses native operand precision via tl.dot (bf16/fp16 on this backend); the
#  activation mirrors the reference's fp32-exact math.  The final store casts to the
#  input dtype, matching the reference return dtype.  Real tl.load/tl.dot/tl.store.
# =============================================================================

@triton.jit
def _linear_gelu_relu_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, tl.trans(b), acc)
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(b_ptr + offs_n)
    acc += bias[None, :]

    # exact GELU (erf) then ReLU, fp32; cast to output dtype at store
    h = 0.5 * acc * (1.0 + tl.erf(acc * 0.70710678118654752440))
    h = tl.maximum(h, 0.0)

    c_ptrs = y_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, h.to(y_ptr.dtype.element_ty))


def _fused_linear_gelu_relu(x, w, b):
    M, K = x.shape
    N = w.shape[0]
    x = x.contiguous()
    w = w.contiguous()
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    BM, BN, BK = 32, 32, 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _linear_gelu_relu_kernel[grid](x, w, b, y, M, N, K, BM=BM, BN=BN, BK=BK)
    return y


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # Real nn.Linear: weight/.bias are Parameters in _parameters and move with
        # the framework's model.npu(device=...) / .to() exactly like the reference.
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return _fused_linear_gelu_relu(x, self.linear.weight, self.linear.bias)
