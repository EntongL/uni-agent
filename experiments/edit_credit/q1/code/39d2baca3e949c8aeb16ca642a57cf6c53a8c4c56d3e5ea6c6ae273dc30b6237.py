import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Linear (matmul):  out[M, N] = relu(X[M, K] @ W[N, K]^T + B[N])
#
# The GEMM is computed as a manual outer-product accumulation
#     acc[m, n] = sum_k x[m, k] * w[n, k]
# using tl.sum of elementwise products.  This avoids tl.dot entirely: on this
# NPU build tl.dot (hardware GEMM) silently produces 0.0 (independent of
# input_precision), which zeroes the whole network.  The manual reduction uses
# only the same elementwise / reduce ops that the softmax kernel uses
# successfully, in full fp32 precision, matching the reference nn.Linear.
#
# Only the valid columns (n < N) are written, and they are computed purely
# from valid inputs, so the returned [M, N] slice is exactly the fp32 result.
#
# relu is fused into the store so no extra pass/round-trip is needed.
# ---------------------------------------------------------------------------
@triton.jit
def _linear_relu_kernel(X, W, B, Out,
                        M, N, K,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                        BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    row_valid = offs_m < M
    col_valid = offs_n < N
    k_valid = offs_k < K

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(x_ptrs, mask=row_valid[:, None] & k_valid[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=col_valid[:, None] & k_valid[None, :], other=0.0)
        acc += tl.sum(a[:, None, :] * b[None, :, :], axis=2)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(B + offs_n, mask=col_valid, other=0.0)
    acc += bias[None, :]

    # relu, then store only the valid columns.
    acc = tl.maximum(acc, 0.0)

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=row_valid[:, None] & col_valid[None, :])


# ---------------------------------------------------------------------------
# Softmax over rows of an (M, N) tensor.  One program per row.
# ---------------------------------------------------------------------------
@triton.jit
def _softmax_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float("-inf")).to(tl.float32)

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    y = e / s

    tl.store(Out + row * N + offs, y, mask=mask)


# ---------------------------------------------------------------------------
# hardtanh: clamp to [-1, 1] (elementwise).  One program per row.
# ---------------------------------------------------------------------------
@triton.jit
def _clamp_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    y = tl.minimum(tl.maximum(x, -1.0), 1.0)

    tl.store(Out + row * N + offs, y, mask=mask)


# ---------------------------------------------------------------------------
# Full forward: fc1 -> relu -> softmax -> hardtanh -> fc2
# ---------------------------------------------------------------------------
def _forward(x, w1, b1, w2, b2):
    M, K = x.shape
    H = w1.shape[0]          # hidden_size
    C = w2.shape[0]          # num_classes
    dev = x.device

    # fc1 + relu
    h1 = torch.empty((M, H), device=dev, dtype=x.dtype)
    _linear_relu_kernel[(triton.cdiv(M, 16), triton.cdiv(H, 16))](
        x, w1, b1, h1, M, H, K, BLOCK_M=16, BLOCK_N=16, BLOCK_K=16)

    # softmax over dim=1
    sm = torch.empty((M, H), device=dev, dtype=x.dtype)
    _softmax_kernel[(M,)](h1, sm, H, BLOCK_N=triton.next_power_of_2(H))

    # hardtanh (clamp to [-1, 1])
    h = torch.empty((M, H), device=dev, dtype=x.dtype)
    _clamp_kernel[(M,)](sm, h, H, BLOCK_N=triton.next_power_of_2(H))

    # fc2
    out = torch.empty((M, C), device=dev, dtype=x.dtype)
    _linear_relu_kernel[(triton.cdiv(M, 16), triton.cdiv(C, 16))](
        h, w2, b2, out, M, C, H, BLOCK_M=16, BLOCK_N=16, BLOCK_K=16)

    return out


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        return _forward(
            x,
            self.fc1.weight, self.fc1.bias,
            self.fc2.weight, self.fc2.bias,
        )
