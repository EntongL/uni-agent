import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: GEMM  y = x @ W^T  (+ optional ReLU)   [Triton dot-product GEMM]
#   x: (M, K)  W: (N, K)  ->  y: (M, N)
#   Each output element is an fp32 dot product over K, accumulated with
#   Kahan (compensated) summation for numerical accuracy.
# ---------------------------------------------------------------------------
@triton.jit
def _gemm_relu_kernel(
    x_ptr, w_ptr, y_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_ym, stride_yn,
    APPLY_RELU: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    # w[m, k] = weight[n, k]  (n is a per-program scalar)
    w_ptrs = w_ptr + offs_n[None, :] * stride_wn + offs_k[None, :] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    comp = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for _ in range(0, K, BLOCK_K):
        mask_k = offs_k < K
        x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[None, :] & mask_k[None, :], other=0.0)
        p = x.to(tl.float32) * w.to(tl.float32)
        # Kahan compensated summation
        y = p - comp
        t = acc + y
        comp = (t - acc) - y
        acc = t
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    if APPLY_RELU:
        acc = tl.maximum(acc, 0.0)

    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


# ---------------------------------------------------------------------------
# Kernel 2: row softmax + hardtanh(0,1)  ->  x: (M, N) in-place
# ---------------------------------------------------------------------------
@triton.jit
def _softmax_hardtanh_kernel(
    x_ptr,
    M, N,
    stride_xm, stride_xn,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    x_ptrs = x_ptr + row * stride_xm + offs_n * stride_xn
    x = tl.load(x_ptrs, mask=mask_n, other=float('-inf')).to(tl.float32)

    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, axis=0)
    sm = exp / denom
    sm = tl.minimum(tl.maximum(sm, 0.0), 1.0)

    tl.store(x_ptrs, sm.to(x_ptr.dtype.element_ty), mask=mask_n)


# ---------------------------------------------------------------------------
# Candidate model
# ---------------------------------------------------------------------------
class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
        self.hardtanh = nn.Hardtanh()
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def _gemm(self, x, weight, apply_relu):
        M, K = x.shape
        N = weight.shape[0]
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = min(triton.next_power_of_2(M), 16)
        BLOCK_N = min(triton.next_power_of_2(N), 32)
        BLOCK_K = min(triton.next_power_of_2(K), 32)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _gemm_relu_kernel[grid](
            x, weight, y,
            M, N, K,
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            y.stride(0), y.stride(1),
            APPLY_RELU=apply_relu,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return y

    def forward(self, x):
        # fc1 + ReLU
        h = self._gemm(x, self.fc1.weight, apply_relu=True)
        # Softmax(dim=1) + Hardtanh
        M, N = h.shape
        _softmax_hardtanh_kernel[(M,)](
            h, M, N,
            h.stride(0), h.stride(1),
            BLOCK_N=triton.next_power_of_2(N),
        )
        # fc2
        out = self._gemm(h, self.fc2.weight, apply_relu=False)
        return out
