import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(
    X, W, Bias, Out,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        a = tl.load(X + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(W + (offs_n[None, :] * K) + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(Bias + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)
    out_ptrs = Out + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _softmax_kernel(
    In, Out, N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    row_max = float('-inf')
    for n0 in range(0, N, BLOCK_N):
        offs = n0 + tl.arange(0, BLOCK_N)
        mask = offs < N
        v = tl.load(In + row * N + offs, mask=mask, other=float('-inf'))
        row_max = tl.maximum(row_max, tl.max(v))
    total = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        offs = n0 + tl.arange(0, BLOCK_N)
        mask = offs < N
        v = tl.load(In + row * N + offs, mask=mask, other=0.0)
        e = tl.exp(v - row_max)
        total += e
        tl.store(Out + row * N + offs, e, mask=mask)
    inv = 1.0 / tl.sum(total)
    for n0 in range(0, N, BLOCK_N):
        offs = n0 + tl.arange(0, BLOCK_N)
        mask = offs < N
        v = tl.load(Out + row * N + offs, mask=mask, other=0.0)
        tl.store(Out + row * N + offs, v * inv, mask=mask)


@triton.jit
def _hardtanh_kernel(
    X, M, N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_cols = tl.cdiv(N, BLOCK)
    row = pid // num_cols
    col = (pid % num_cols) * BLOCK + tl.arange(0, BLOCK)
    mask = col < N
    ptr = X + row * N + col
    v = tl.load(ptr, mask=mask, other=0.0)
    v = tl.minimum(tl.maximum(v, -1.0), 1.0)
    tl.store(ptr, v, mask=mask)


@triton.jit
def _linear_kernel(
    X, W, Bias, Out,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        a = tl.load(X + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(W + (offs_n[None, :] * K) + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(Bias + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    out_ptrs = Out + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        M = x.shape[0]
        x2d = x.reshape(M, self.input_size)
        x2d = x2d.contiguous()

        hidden = torch.empty((M, self.hidden_size), dtype=torch.float32, device=x.device)
        grid1 = (triton.cdiv(M, 16) * triton.cdiv(self.hidden_size, 64),)
        _linear_relu_kernel[grid1](
            x2d, self.fc1.weight, self.fc1.bias, hidden,
            M, self.hidden_size, self.input_size,
            BLOCK_M=16, BLOCK_N=64, BLOCK_K=64,
            num_warps=4,
        )

        after_softmax = torch.empty((M, self.hidden_size), dtype=torch.float32, device=x.device)
        _softmax_kernel[(M,)](hidden, after_softmax, self.hidden_size,
                              BLOCK_N=512, num_warps=4)

        _hardtanh_kernel[(triton.cdiv(M, 1) * triton.cdiv(self.hidden_size, 512),)](
            after_softmax, M, self.hidden_size, BLOCK=512, num_warps=4,
        )

        out = torch.empty((M, self.num_classes), dtype=torch.float32, device=x.device)
        grid2 = (triton.cdiv(M, 16) * triton.cdiv(self.num_classes, 16),)
        _linear_kernel[grid2](
            after_softmax, self.fc2.weight, self.fc2.bias, out,
            M, self.num_classes, self.hidden_size,
            BLOCK_M=16, BLOCK_N=16, BLOCK_K=64,
            num_warps=4,
        )
        return out.reshape(x.shape)
