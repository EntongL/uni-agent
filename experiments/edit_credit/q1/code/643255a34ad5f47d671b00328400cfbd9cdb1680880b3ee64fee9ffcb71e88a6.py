import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu_kernel(
    X, W, B, OUT,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # OUT[m, n] = relu( sum_k X[m,k] * W[n,k] ) + B[n]
    # fp32 accumulation; output rounded to fp16 to mimic torch fp16 storage
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a_ptrs = X + (offs_m[:, None] * K) + (k0 + offs_k[None, :])
        b_ptrs = W + (offs_n[None, :] * K) + (k0 + offs_k[:, None])
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)

    bvec = tl.load(B + offs_n, mask=n_mask, other=0.0)
    acc = acc + bvec[None, :]
    acc = tl.maximum(acc, 0.0)  # ReLU
    acc = acc.to(tl.float16)

    out_ptrs = OUT + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _softmax_kernel(
    X, OUT,
    M, N,
    BLOCK_N: tl.constexpr,
):
    # softmax over dim=1 (the N axis) for each row m, fp16 like torch
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    x = tl.load(X + row * N + offs_n, mask=n_mask, other=float("-inf")).to(tl.float16)
    x = tl.where(n_mask, x, float("-inf")).to(tl.float16)
    mx = tl.max(x, axis=0)
    e = tl.exp(x - mx)
    e = tl.where(n_mask, e, 0.0).to(tl.float16)
    s = tl.sum(e, axis=0)
    out = (e / s).to(tl.float16)
    tl.store(OUT + row * N + offs_n, out, mask=n_mask)


@triton.jit
def _hardtanh_kernel(
    X, OUT,
    M, N,
    BLOCK_N: tl.constexpr,
):
    # hardtanh: clamp to [-1, 1]
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    x = tl.load(X + row * N + offs_n, mask=n_mask, other=0.0).to(tl.float16)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    tl.store(OUT + row * N + offs_n, x, mask=n_mask)


@triton.jit
def _gemm_kernel(
    X, W, B, OUT,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # OUT[m, n] = sum_k X[m,k] * W[n,k] + B[n]
    # fp32 accumulation; output rounded to fp16 to mimic torch fp16 storage
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a_ptrs = X + (offs_m[:, None] * K) + (k0 + offs_k[None, :])
        b_ptrs = W + (offs_n[None, :] * K) + (k0 + offs_k[:, None])
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)

    bvec = tl.load(B + offs_n, mask=n_mask, other=0.0)
    acc = acc + bvec[None, :]
    acc = acc.to(tl.float16)

    out_ptrs = OUT + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
        self.hardtanh = nn.Hardtanh()
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        M, K1 = x.shape
        N1 = self.fc1.out_features  # hidden_size
        K2 = N1
        N2 = self.fc2.out_features  # num_classes

        w1 = self.fc1.weight  # (N1, K1)
        b1 = self.fc1.bias    # (N1,)
        w2 = self.fc2.weight  # (N2, K2)
        b2 = self.fc2.bias    # (N2,)

        dev = x.device
        h = torch.empty((M, N1), device=dev, dtype=x.dtype)
        _gemm_relu_kernel[(triton.cdiv(M, 16) * triton.cdiv(N1, 64),)](
            x, w1, b1, h, M, N1, K1,
            BLOCK_M=16, BLOCK_N=64, BLOCK_K=64,
        )

        sm = torch.empty((M, N1), device=dev, dtype=x.dtype)
        _softmax_kernel[(M,)](h, sm, M, N1, BLOCK_N=triton.next_power_of_2(N1))

        ht = torch.empty((M, N1), device=dev, dtype=x.dtype)
        _hardtanh_kernel[(M,)](sm, ht, M, N1, BLOCK_N=triton.next_power_of_2(N1))

        out = torch.empty((M, N2), device=dev, dtype=x.dtype)
        _gemm_kernel[(triton.cdiv(M, 16) * triton.cdiv(N2, 16),)](
            ht, w2, b2, out, M, N2, K2,
            BLOCK_M=16, BLOCK_N=16, BLOCK_K=64,
        )

        return out
