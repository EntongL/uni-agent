import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                        M, N, K,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < M
    mask_n = rn < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        a = tl.load(x_ptr + rm[:, None] * K + rk[None, :],
                    mask=mask_m[:, None] & (rk[None, :] < K), other=0.0)
        b = tl.load(w_ptr + rn[None, :] * K + rk[:, None],
                    mask=mask_n[None, :] & (rk[:, None] < K), other=0.0)
        acc += tl.dot(a, b)
    bias = tl.load(b_ptr + rn, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _softmax_hardtanh_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=-float('inf')).to(tl.float32)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    p = tl.minimum(tl.maximum(p, -1.0), 1.0)
    tl.store(out_ptr + row * N + offs, p, mask=mask)


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   M, N, K,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < M
    mask_n = rn < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        a = tl.load(x_ptr + rm[:, None] * K + rk[None, :],
                    mask=mask_m[:, None] & (rk[None, :] < K), other=0.0)
        b = tl.load(w_ptr + rn[None, :] * K + rk[:, None],
                    mask=mask_n[None, :] & (rk[:, None] < K), other=0.0)
        acc += tl.dot(a, b)
    bias = tl.load(b_ptr + rn, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K1 = self.input_size
        N1 = self.hidden_size
        K2 = self.hidden_size
        N2 = self.num_classes

        h = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        BM, BN, BK = 16, 64, 64
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN))
        _linear_relu_kernel[grid1](x, self.fc1.weight, self.fc1.bias, h, M, N1, K1,
                                   BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)

        s = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        BNs = triton.next_power_of_2(N1)
        _softmax_hardtanh_kernel[(M,)](h, s, N1, BLOCK_N=BNs)

        y = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        BM2, BN2, BK2 = 16, 32, 64
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _linear_kernel[grid2](s, self.fc2.weight, self.fc2.bias, y, M, N2, K2,
                              BLOCK_M=BM2, BLOCK_N=BN2, BLOCK_K=BK2)
        return y
