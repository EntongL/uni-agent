import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fc1_relu_kernel(x_ptr, w1_ptr, b1_ptr, out_ptr,
                      M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        a = tl.load(x_ptr + rm[:, None] * K + rk[None, :],
                    mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        b = tl.load(w1_ptr + rn[None, :] * K + rk[:, None],
                    mask=(rn[None, :] < N) & (rk[:, None] < K), other=0.0)
        acc = tl.dot(a, b)
    bias = tl.load(b1_ptr + rn, mask=rn < N, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0.0)  # ReLU
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    y = e / s
    tl.store(out_ptr + row * N + offs, y, mask=mask)


@triton.jit
def _fc2_kernel(h_ptr, w2_ptr, b2_ptr, out_ptr,
                M, N, K,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        a = tl.load(h_ptr + rm[:, None] * K + rk[None, :],
                    mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        b = tl.load(w2_ptr + rn[None, :] * K + rk[:, None],
                    mask=(rn[None, :] < N) & (rk[:, None] < K), other=0.0)
        acc = tl.dot(a, b)
    bias = tl.load(b2_ptr + rn, mask=rn < N, other=0.0)
    acc = acc + bias[None, :]
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        M, K = x.shape
        N = self.fc1.out_features
        C = self.fc2.out_features

        x2d = x.contiguous()
        w1 = self.fc1.weight  # (N, K)
        b1 = self.fc1.bias    # (N,)
        w2 = self.fc2.weight  # (C, N)
        b2 = self.fc2.bias    # (C,)

        h = torch.empty((M, N), dtype=x2d.dtype, device=x2d.device)
        BM, BN, BK = 16, 64, 64
        _fc1_relu_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x2d, w1, b1, h, M, N, K, BM=BM, BN=BN, BK=BK)

        y = torch.empty((M, N), dtype=h.dtype, device=h.device)
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_kernel[(M,)](h, y, M, N, BLOCK_N=BLOCK_N)

        out = torch.empty((M, C), dtype=h.dtype, device=h.device)
        BM2, BN2, BK2 = 16, 16, 16
        _fc2_kernel[(triton.cdiv(M, BM2), triton.cdiv(C, BN2))](
            y, w2, b2, out, M, C, N, BM=BM2, BN=BN2, BK=BK2)

        return out
