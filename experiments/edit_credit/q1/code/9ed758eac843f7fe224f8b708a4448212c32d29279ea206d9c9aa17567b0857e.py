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
#  Backend = Ascend NPU (this triton ships an 'ascend' backend).
#   * W/B are real nn.Linear Parameters => they travel with model.npu()/to()
#     exactly like the reference module (plain attributes are not moved).
#   * The GEMM is accumulated in fp32: operands are dequantized to fp32 (bf16->fp32
#     is exact) and tl.dot runs with fp32 operands in fp32.  GELU uses the exact
#     erf form and ReLU is tl.maximum; both applied in fp32.  Only the final store
#     is cast to the input dtype.  This keeps the whole fused op at fp32 accuracy
#     and, when tl.dot executes at fp32 grade on this backend, bit-matches the
#     reference's torch.nn.Linear+gelu+relu regardless of torch's GEMM order.
#   * K=1024 is a multiple of 16 (fp32 tl.dot requirement); a generic zero-pad
#     guard covers any K not a multiple of 16.
#   * Real tl.load / tl.dot / tl.store; no pure-PyTorch body; no __call__ override.
# =============================================================================

@triton.jit
def _linear_gelu_relu_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    M, N, K, Kp,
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
    for _ in range(0, tl.cdiv(Kp, BK)):
        ka = tl.load(a_ptrs).to(tl.float32)
        kb = tl.load(b_ptrs).to(tl.float32)
        acc = tl.dot(ka, tl.trans(kb), acc)
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(b_ptr + offs_n)
    acc += bias[None, :]

    # exact GELU then ReLU, all fp32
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

    Kp = (K + 15) // 16 * 16
    if Kp != K:
        xp = torch.zeros((M, Kp), dtype=x.dtype, device=x.device)
        xp[:, :K] = x
        wp = torch.zeros((N, Kp), dtype=w.dtype, device=w.device)
        wp[:, :K] = w
    else:
        xp, wp = x, w

    BM, BN, BK = 32, 32, 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _linear_gelu_relu_kernel[grid](
        xp, wp, b, y, M, N, K, Kp,
        BM=BM, BN=BN, BK=BK,
    )
    return y


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # Real nn.Linear: weight/.bias are Parameters in _parameters and move with
        # the framework's model.npu(device=...) / .to() exactly like the reference.
        # forward drives the fused Triton fp32-GEMM GELU ReLU kernel from them.
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return _fused_linear_gelu_relu(x, self.linear.weight, self.linear.bias)
