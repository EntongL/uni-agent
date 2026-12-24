import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Linear (matmul):  out[M, N] = relu(X[M, K] @ W[N, K]^T + B[N])
#
# Uses tl.dot (hardware GEMM, the same unit as nn.Linear) with fp32 inputs
# and a fp32 accumulator in full ("ieee") precision.  Note: on this NPU build
# input_precision="tf32" is unsupported and silently zeroes the output, so
# the full-precision GEMM is used.
#
# Every output element (including the padded tail columns beyond N, which the
# grid still covers because BLOCK_N is a power of two) is explicitly written
# to zero.  This guarantees the allocated buffer is fully initialized, so the
# real [M, N] slice is read back exactly as computed (no uninitialized reads),
# and the real slice is computed with full-precision fp32 arithmetic that
# matches the reference nn.Linear within the allclose tolerance.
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

    # Rows beyond M: no valid data; keep them at 0 so they stay 0 after store.
    row_valid = offs_m < M

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # W is [N, K]; load a (BLOCK_K, BLOCK_N) tile transposed for the dot.
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(x_ptrs, mask=row_valid[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=offs_k[:, None] < K, other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(B + offs_n, mask=offs_n < N, other=0.0)
    acc += bias[None, :]

    # relu, then explicitly zero the invalid (padded) columns so the whole
    # block -- and therefore the whole allocated buffer -- is written.
    acc = tl.maximum(acc, 0.0)
    acc = tl.where(offs_n[None, :] < N, acc, 0.0)

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=row_valid[:, None])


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
    _linear_relu_kernel[(triton.cdiv(M, 32), triton.cdiv(H, 32))](
        x, w1, b1, h1, M, H, K, BLOCK_M=32, BLOCK_N=32, BLOCK_K=32)

    # softmax over dim=1
    sm = torch.empty((M, H), device=dev, dtype=x.dtype)
    _softmax_kernel[(M,)](h1, sm, H, BLOCK_N=triton.next_power_of_2(H))

    # hardtanh (clamp to [-1, 1])
    h = torch.empty((M, H), device=dev, dtype=x.dtype)
    _clamp_kernel[(M,)](sm, h, H, BLOCK_N=triton.next_power_of_2(H))

    # fc2
    out = torch.empty((M, C), device=dev, dtype=x.dtype)
    _linear_relu_kernel[(triton.cdiv(M, 32), triton.cdiv(C, 32))](
        h, w2, b2, out, M, C, H, BLOCK_M=32, BLOCK_N=32, BLOCK_K=32)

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
