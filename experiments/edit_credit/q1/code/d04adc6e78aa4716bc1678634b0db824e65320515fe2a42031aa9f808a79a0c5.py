import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_relu_kernel(X, W, Bias, Out, M, N, K,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = X + offs_m[:, None] * K
    w_ptrs = W + offs_n[None, :] * K

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        x = tl.load(x_ptrs + offs_k[None, :], mask=k_mask[None, :], other=0.0)
        w = tl.load(w_ptrs + offs_k[:, None], mask=k_mask[:, None], other=0.0)
        acc += tl.dot(x, w)

    bias = tl.load(Bias + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _softmax_hardtanh_kernel(In, Out, N):
    row = tl.program_id(0)
    offs = tl.arange(0, 1024)
    mask = offs < N
    x = tl.load(In + row * N + offs, mask=mask, other=-float('inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    e = e / tl.sum(e, axis=0)
    e = tl.minimum(tl.maximum(e, -1.0), 1.0)
    tl.store(Out + row * N + offs, e, mask=mask)


@triton.jit
def _matmul_kernel(X, W, Bias, Out, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = X + offs_m[:, None] * K
    w_ptrs = W + offs_n[None, :] * K

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        x = tl.load(x_ptrs + offs_k[None, :], mask=k_mask[None, :], other=0.0)
        w = tl.load(w_ptrs + offs_k[:, None], mask=k_mask[:, None], other=0.0)
        acc += tl.dot(x, w)

    bias = tl.load(Bias + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.w1 = torch.randn(hidden_size, input_size, dtype=torch.float32) * 0.02
        self.b1 = torch.zeros(hidden_size, dtype=torch.float32)
        self.w2 = torch.randn(num_classes, hidden_size, dtype=torch.float32) * 0.02
        self.b2 = torch.zeros(num_classes, dtype=torch.float32)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        dev = x.device

        hidden = torch.empty((M, self.hidden_size), dtype=torch.float32, device=dev)
        soft = torch.empty((M, self.hidden_size), dtype=torch.float32, device=dev)
        out = torch.empty((M, self.num_classes), dtype=torch.float32, device=dev)

        BM, BN, BK = 16, 128, 64
        grid1 = (triton.cdiv(M, BM) * triton.cdiv(self.hidden_size, BN),)
        _matmul_relu_kernel[grid1](x, self.w1, self.b1, hidden,
                                   M, self.hidden_size, self.input_size,
                                   BM=BM, BN=BN, BK=BK)

        grid2 = (M,)
        _softmax_hardtanh_kernel[grid2](hidden, soft, self.hidden_size)

        grid3 = (triton.cdiv(M, BM) * triton.cdiv(self.num_classes, BN),)
        _matmul_kernel[grid3](soft, self.w2, self.b2, out,
                              M, self.num_classes, self.hidden_size,
                              BM=BM, BN=BN, BK=BK)
        return out
