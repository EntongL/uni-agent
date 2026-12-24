import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu(X, W, B, Y, M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc, input_precision="ieee")
        x_ptrs += BK
        w_ptrs += BK
    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)
    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _softmax_ht(A, Y, M, N, BN: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BN)
    mask = offs_n < N
    ptrs = A + row * N + offs_n
    a = tl.load(ptrs, mask=mask, other=float('-inf'))
    row_max = tl.max(a, axis=0)
    e = tl.exp(a - row_max)
    denom = tl.sum(e, axis=0)
    s = e / denom
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)
    tl.store(ptrs, s, mask=mask)


@triton.jit
def _linear(A, W, B, Y, M, N, K,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc, input_precision="ieee")
        a_ptrs += BK
        w_ptrs += BK
    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]
    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        dev = x.device
        w1 = self.fc1.weight.to(dev).contiguous()
        b1 = self.fc1.bias.to(dev).contiguous()
        w2 = self.fc2.weight.to(dev).contiguous()
        b2 = self.fc2.bias.to(dev).contiguous()

        x = x.contiguous()
        M = x.shape[0]
        NIN = self.input_size
        NHID = self.hidden_size
        NOUT = self.num_classes

        h1 = torch.empty((M, NHID), dtype=torch.float32, device=dev)
        BM1, BN1, BK1 = 16, 64, 64
        _linear_relu[(triton.cdiv(M, BM1), triton.cdiv(NHID, BN1))](
            x, w1, b1, h1, M, NHID, NIN, BM=BM1, BN=BN1, BK=BK1)

        _softmax_ht[(M,)](h1, h1, M, NHID, BN=triton.next_power_of_2(NHID))

        y = torch.empty((M, NOUT), dtype=torch.float32, device=dev)
        BM2, BN2, BK2 = 16, 16, 64
        _linear[(triton.cdiv(M, BM2), triton.cdiv(NOUT, BN2))](
            h1, w2, b2, y, M, NOUT, NHID, BM=BM2, BN=BN2, BK=BK2)
        return y
