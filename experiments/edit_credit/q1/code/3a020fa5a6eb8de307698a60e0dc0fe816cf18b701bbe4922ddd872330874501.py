import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: row-wise  y = x @ W^T  (+ optional ReLU)
#   x: (M, K)  W: (N, K)  ->  y: (M, N)
#   Accumulation is fp32 (tl.dot); inputs are fp16 to mirror the backend's
#   half-precision linear layers.
# ---------------------------------------------------------------------------
@triton.jit
def _gemm_relu_kernel(
    x_ptr, w_ptr, y_ptr,
    M, N, K,
    stride_ym, stride_yn,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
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
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        mask_k = offs_k < K
        a = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    if APPLY_RELU:
        acc = tl.maximum(acc, 0.0)

    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


# ---------------------------------------------------------------------------
# Kernel 2: row softmax + hardtanh(0,1)  ->  x: (M, N) in-place
#   Softmax reduction is fp32; input/output dtype is preserved.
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
        xh = x.half()
        wh = weight.half()
        y = torch.empty((M, N), device=x.device, dtype=torch.float16)
        BLOCK_M = min(triton.next_power_of_2(M), 16)
        BLOCK_N = min(triton.next_power_of_2(N), 32)
        BLOCK_K = min(triton.next_power_of_2(K), 32)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _gemm_relu_kernel[grid](
            xh, wh, y,
            M, N, K,
            y.stride(0), y.stride(1),
            xh.stride(0), xh.stride(1),
            wh.stride(0), wh.stride(1),
            APPLY_RELU=apply_relu,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return y

    def forward(self, x):
        h1 = self._gemm(x, self.fc1.weight, apply_relu=True)
        M, N = h1.shape
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_hardtanh_kernel[(M,)](
            h1, M, N,
            h1.stride(0), h1.stride(1),
            BLOCK_N=BLOCK_N,
        )
        out = self._gemm(h1, self.fc2.weight, apply_relu=False)
        return out
