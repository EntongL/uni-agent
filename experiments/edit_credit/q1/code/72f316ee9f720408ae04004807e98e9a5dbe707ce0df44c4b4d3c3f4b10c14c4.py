import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fc1_relu_kernel(x_ptr, w1_ptr, b1_ptr, out_ptr,
                      M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M

    x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = w_ptr + (offs_n[:, None] * K) + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs)
        acc += tl.dot(x, tl.trans(w))
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b1_ptr + offs_n)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)

    out_ptrs = out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None])


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, N):
    row = tl.program_id(0)
    offs_n = tl.arange(0, N)
    x = tl.load(x_ptr + row * N + offs_n)
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, axis=0)
    out = exp / denom
    tl.store(out_ptr + row * N + offs_n, out)


@triton.jit
def _hardtanh_fc2_kernel(h_ptr, w2_ptr, b2_ptr, out_ptr,
                         M, N, K,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    h_ptrs = h_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = w_ptr + (offs_n[:, None] * K) + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        h = tl.load(h_ptrs, mask=m_mask[:, None], other=0.0)
        h = tl.minimum(tl.maximum(h, -1.0), 1.0)
        w = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
        acc += tl.dot(h, tl.trans(w))
        h_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b2_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    out_ptrs = out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K1 = self.input_size
        N1 = self.hidden_size
        K2 = self.hidden_size
        N2 = self.num_classes

        w1 = self.fc1.weight.contiguous()
        b1 = self.fc1.bias.contiguous()
        w2 = self.fc2.weight.contiguous()
        b2 = self.fc2.bias.contiguous()

        h = torch.empty((M, N1), dtype=torch.float32, device=x.device)
        s = torch.empty((M, N1), dtype=torch.float32, device=x.device)
        out = torch.empty((M, N2), dtype=torch.float32, device=x.device)

        BM1, BN1, BK1 = 16, 64, 64
        grid1 = ((M // BM1) * (N1 // BN1),)
        _fc1_relu_kernel[grid1](x, w1, b1, h, M, N1, K1,
                                BM=BM1, BN=BN1, BK=BK1)

        grid_s = (M,)
        _softmax_kernel[grid_s](h, s, N1)

        BM2, BN2, BK2 = 16, 16, 64
        grid2 = ((M // BM2),)
        _hardtanh_fc2_kernel[grid2](s, w2, b2, out, M, N2, K2,
                                    BM=BM2, BN=BN2, BK=BK2)

        return out
