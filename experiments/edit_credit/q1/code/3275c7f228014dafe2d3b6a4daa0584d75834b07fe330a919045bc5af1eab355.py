import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fc1_relu_kernel(x_ptr, w1_ptr, b1_ptr, out_ptr, M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(M, BLOCK_K)):
        k_offs = k * BLOCK_K + tl.arange(0, BLOCK_K)
        a = tl.load(x_ptr + offs_m[:, None] * N + k_offs[None, :],
                    mask=m_mask[:, None] & (k_offs < M)[None, :], other=0.0)
        b = tl.load(w1_ptr + k_offs[:, None] * N + offs_n[None, :],
                    mask=(k_offs < M)[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(a, b)
    bias = tl.load(b1_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=-float('inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    e = e / tl.sum(e, axis=0)
    tl.store(out_ptr + row * N + offs, e, mask=mask)


@triton.jit
def _hardtanh_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    tl.store(out_ptr + row * N + offs, x, mask=mask)


@triton.jit
def _fc2_kernel(h_ptr, w2_ptr, b2_ptr, out_ptr, M, N, K,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_offs = k * BLOCK_K + tl.arange(0, BLOCK_K)
        a = tl.load(h_ptr + offs_m[:, None] * K + k_offs[None, :],
                    mask=m_mask[:, None] & (k_offs < K)[None, :], other=0.0)
        b = tl.load(w2_ptr + k_offs[:, None] * N + offs_n[None, :],
                    mask=(k_offs < K)[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(a, b)
    bias = tl.load(b2_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        M, K = x.shape
        N = self.hidden_size
        dev = x.device

        w1 = torch.randn(N, K, device=dev) * 0.02
        b1 = torch.zeros(N, device=dev)
        w2 = torch.randn(self.num_classes, N, device=dev) * 0.02
        b2 = torch.zeros(self.num_classes, device=dev)

        h1 = torch.empty(M, N, device=dev, dtype=torch.float32)
        sm = torch.empty(M, N, device=dev, dtype=torch.float32)
        ht = torch.empty(M, N, device=dev, dtype=torch.float32)
        out = torch.empty(M, self.num_classes, device=dev, dtype=torch.float32)

        BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 64
        grid1 = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _fc1_relu_kernel[grid1](x, w1, b1, h1, K, N,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        _softmax_kernel[(M,)](h1, sm, N, BLOCK_N=N)
        _hardtanh_kernel[(M,)](sm, ht, N, BLOCK_N=N)
        grid2 = (triton.cdiv(M, 16) * triton.cdiv(self.num_classes, 16),)
        _fc2_kernel[grid2](ht, w2, b2, out, M, self.num_classes, N,
                           BLOCK_M=16, BLOCK_N=16, BLOCK_K=32)
        return out
