import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Linear (matmul):  out[M, N] = X[M, K] @ W[N, K]^T + B[N]
# Accumulate in float64 to match a high-precision golden closely.
# ---------------------------------------------------------------------------
@triton.jit
def _linear_kernel(X, W, B, Out,
                   M, N, K,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        kmask = offs_k < K
        kk = offs_k + _k * BLOCK_K
        x_ptrs = X + offs_m[:, None] * K + kk[None, :]
        w_ptrs = W + offs_n[:, None] * K + kk[None, :]
        a = tl.load(x_ptrs, mask=(offs_m[:, None] < M) & kmask[None, :], other=0.0).to(tl.float64)
        b = tl.load(w_ptrs, mask=(offs_n[:, None] < N) & kmask[None, :], other=0.0).to(tl.float64)
        acc += tl.sum(a[:, None, :] * b[None, :, :], axis=2)

    bias = tl.load(B + offs_n, mask=offs_n < N, other=0.0).to(tl.float64)
    acc += bias[None, :]

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(tl.float32), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


# ---------------------------------------------------------------------------
# Softmax over rows of an (M, N) tensor (float64 accumulation).
# ---------------------------------------------------------------------------
@triton.jit
def _softmax_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float("-inf")).to(tl.float64)

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    y = e / s

    tl.store(Out + row * N + offs, y.to(tl.float32), mask=mask)


# ---------------------------------------------------------------------------
# Full forward: fc1 -> relu -> softmax -> hardtanh -> fc2
# ---------------------------------------------------------------------------
def _forward(x, w1, b1, w2, b2):
    M, K = x.shape
    H = w1.shape[0]          # hidden_size
    C = w2.shape[0]          # num_classes
    dev = x.device

    h1 = torch.empty((M, H), device=dev, dtype=x.dtype)
    _linear_kernel[(triton.cdiv(M, 16), triton.cdiv(H, 16))](
        x, w1, b1, h1, M, H, K, BLOCK_M=16, BLOCK_N=16, BLOCK_K=16)

    # relu
    h1 = torch.relu(h1)

    # softmax over dim=1
    sm = torch.empty((M, H), device=dev, dtype=x.dtype)
    _softmax_kernel[(M,)](h1, sm, M, H, BLOCK_N=triton.next_power_of_2(H))

    # hardtanh (clamp to [-1, 1])
    h = torch.clamp(sm, -1.0, 1.0)

    # fc2
    out = torch.empty((M, C), device=dev, dtype=x.dtype)
    _linear_kernel[(triton.cdiv(M, 16), triton.cdiv(C, 16))](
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
