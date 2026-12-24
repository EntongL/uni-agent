import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fc1_relu_kernel(X, W1, B1, Out, M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        x = tl.load(X + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(W1 + (offs_k[:, None] * N) + offs_n[None, :],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(x, w)

    bias = tl.load(B1 + offs_n, mask=n_mask, other=0.0)
    y = acc + bias[None, :]
    y = tl.maximum(y, 0.0)
    tl.store(Out + (offs_m[:, None] * N) + offs_n[None, :], y,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _softmax_hardtanh_kernel(In, Out, N):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    x = tl.load(In + row * N + offs)
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    y = e / tl.sum(e, axis=0)
    y = tl.minimum(tl.maximum(y, -1.0), 1.0)
    tl.store(Out + row * N + offs, y)


@triton.jit
def _fc2_kernel(X, W2, B2, Out, M, N, K,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        x = tl.load(X + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(W2 + (offs_k[:, None] * N) + offs_n[None, :],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(x, w)

    bias = tl.load(B2 + offs_n, mask=n_mask, other=0.0)
    y = acc + bias[None, :]
    tl.store(Out + (offs_m[:, None] * N) + offs_n[None, :], y,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        w1 = torch.randn(hidden_size, input_size, device='cpu') * 0.02
        b1 = torch.zeros(hidden_size, device='cpu')
        w2 = torch.randn(num_classes, hidden_size, device='cpu') * 0.02
        b2 = torch.zeros(num_classes, device='cpu')
        self._w1 = w1
        self._b1 = b1
        self._w2 = w2
        self._b2 = b2

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.hidden_size
        device = x.device

        w1 = self._w1.to(device=device, dtype=x.dtype)
        b1 = self._b1.to(device=device, dtype=x.dtype)
        w2 = self._w2.to(device=device, dtype=x.dtype)
        b2 = self._b2.to(device=device, dtype=x.dtype)

        h1 = torch.empty((M, N), device=device, dtype=x.dtype)
        h2 = torch.empty((M, N), device=device, dtype=x.dtype)
        out = torch.empty((M, self.num_classes), device=device, dtype=x.dtype)

        BM, BN, BK = 32, 64, 64
        grid1 = (tl.cdiv(M, BM) * tl.cdiv(N, BN),)
        _fc1_relu_kernel[grid1](x, w1, b1, h1, M, N, K,
                                BM=BM, BN=BN, BK=BK)

        grid2 = (M,)
        _softmax_hardtanh_kernel[grid2](h1, h2, N)

        BN2 = 16
        grid3 = (tl.cdiv(M, BM) * tl.cdiv(self.num_classes, BN2),)
        _fc2_kernel[grid3](h2, w2, b2, out, M, self.num_classes, N,
                           BM=BM, BN=BN2, BK=BK)
        return out
