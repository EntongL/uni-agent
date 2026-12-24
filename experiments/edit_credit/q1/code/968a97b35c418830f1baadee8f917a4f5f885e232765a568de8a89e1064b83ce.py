import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_row(X, W, B, Y, row, K, N,
                     BK: tl.constexpr, BN: tl.constexpr):
    offs_k = tl.arange(0, BK)
    x_row = X + row * K
    for k0 in range(0, K, BK):
        xk = tl.load(x_row + k0 + offs_k)
        for n0 in range(0, N, BN):
            offs_n = n0 + tl.arange(0, BN)
            acc = tl.zeros((BN,), dtype=tl.float32)
            for j in range(0, BK):
                wcol = tl.load(W + (n0 + tl.arange(0, BN)) * K + k0 + j)
                acc += xk[j] * wcol
            b = tl.load(B + n0 + tl.arange(0, BN))
            acc = tl.maximum(acc + b, 0.0)
            tl.store(Y + row * N + n0 + tl.arange(0, BN), acc)


@triton.jit
def _softmax_ht_row(A, Y, row, N, BN: tl.constexpr):
    offs_n = tl.arange(0, BN)
    mask = offs_n < N
    ptrs = A + row * N + offs_n
    a = tl.load(ptrs, mask=mask, other=float('-inf'))
    row_max = tl.max(a, axis=0)
    e = tl.exp(a - row_max)
    denom = tl.sum(e, axis=0)
    s = e / denom
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)
    tl.store(Y + row * N + offs_n, s, mask=mask)


@triton.jit
def _linear_row(A, W, B, Y, row, K, N,
                BK: tl.constexpr, BN: tl.constexpr):
    offs_k = tl.arange(0, BK)
    a_row = A + row * K
    for k0 in range(0, K, BK):
        ak = tl.load(a_row + k0 + offs_k)
        for n0 in range(0, N, BN):
            offs_n = n0 + tl.arange(0, BN)
            acc = tl.zeros((BN,), dtype=tl.float32)
            for j in range(0, BK):
                wcol = tl.load(W + (n0 + tl.arange(0, BN)) * K + k0 + j)
                acc += ak[j] * wcol
            b = tl.load(B + n0 + tl.arange(0, BN))
            tl.store(Y + row * N + n0 + tl.arange(0, BN), acc + b)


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
        _linear_relu_row[(M,)](x, w1, b1, h1, M, NIN, NHID,
                               BK=32, BN=32)
        _softmax_ht_row[(M,)](h1, h1, M, NHID, BN=triton.next_power_of_2(NHID))

        y = torch.empty((M, NOUT), dtype=torch.float32, device=dev)
        _linear_row[(M,)](h1, w2, b2, y, M, NHID, NOUT,
                          BK=32, BN=32)
        return [y[i] for i in range(M)]
