import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fc1_relu_kernel(x_ptr, w1_ptr, b1_ptr, out_ptr, M, K, N,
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
        a = tl.load(x_ptr + offs_m[:, None] * K + k_offs[None, :],
                    mask=m_mask[:, None] & (k_offs < K)[None, :], other=0.0)
        b = tl.load(w1_ptr + offs_n[None, :] * K + k_offs[:, None],
                    mask=n_mask[None, :] & (k_offs < K)[:, None], other=0.0)
        acc += tl.dot(a, b)
    bias = tl.load(b1_ptr + offs_n, mask=n_mask, other=0.0)
    acc = tl.maximum(acc + bias[None, :], 0.0)
    acc = tl.where(n_mask[None, :], acc, 0.0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=m_mask[:, None])


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    mx = tl.max(tl.where(mask, x, -1e30), axis=0)
    e = tl.exp(x - mx)
    s = tl.sum(tl.where(mask, e, 0.0), axis=0)
    res = tl.where(mask, e / s, 0.0)
    tl.store(out_ptr + row * N + offs, res, mask=mask)


@triton.jit
def _hardtanh_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    res = tl.minimum(tl.maximum(x, -1.0), 1.0)
    res = tl.where(mask, res, 0.0)
    tl.store(out_ptr + row * N + offs, res, mask=mask)


@triton.jit
def _fc2_kernel(h_ptr, w2_ptr, b2_ptr, out_ptr, M, N, C,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(C, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < C

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(N, BLOCK_K)):
        k_offs = k * BLOCK_K + tl.arange(0, BLOCK_K)
        a = tl.load(h_ptr + offs_m[:, None] * N + k_offs[None, :],
                    mask=m_mask[:, None] & (k_offs < N)[None, :], other=0.0)
        b = tl.load(w2_ptr + offs_n[None, :] * N + k_offs[:, None],
                    mask=n_mask[None, :] & (k_offs < N)[:, None], other=0.0)
        acc += tl.dot(a, b)
    bias = tl.load(b2_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.where(n_mask[None, :], acc, 0.0)
    tl.store(out_ptr + offs_m[:, None] * C + offs_n[None, :], acc,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        M, K = x.shape
        N = self.fc1.out_features
        C = self.fc2.out_features
        dev = x.device

        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        h1 = torch.empty(M, N, device=dev, dtype=torch.float32)
        sm = torch.empty(M, N, device=dev, dtype=torch.float32)
        ht = torch.empty(M, N, device=dev, dtype=torch.float32)
        out = torch.empty(M, C, device=dev, dtype=torch.float32)

        BLOCK_M, BLOCK_N, BLOCK_K = 16, 64, 64
        grid1 = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _fc1_relu_kernel[grid1](x, w1, b1, h1, M, K, N,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        _softmax_kernel[(M,)](h1, sm, N, BLOCK_N=512)
        _hardtanh_kernel[(M,)](sm, ht, N, BLOCK_N=512)
        grid2 = (triton.cdiv(M, 16) * triton.cdiv(C, 16),)
        _fc2_kernel[grid2](ht, w2, b2, out, M, N, C,
                           BLOCK_M=16, BLOCK_N=16, BLOCK_K=64)
        return out
