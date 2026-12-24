import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # out = relu(x @ w.T + b),  x:(M,K) w:(N,K) b:(N,) out:(M,N)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        k_off = k + offs_k
        k_mask = k_off < K
        a = tl.load(x_ptr + offs_m[:, None] * K + k_off[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptr + offs_n[:, None] * K + k_off[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0.0)

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _row_softmax_hardtanh(
    x_ptr, out_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(x_ptr + row * N + offs, mask=mask, other=-float('inf'))
    x = tl.maximum(x, 0.0)
    row_max = tl.max(x, axis=0)
    exp = tl.exp(x - row_max)
    denom = tl.sum(exp, axis=0)
    p = exp / denom
    p = tl.minimum(tl.maximum(p, -1.0), 1.0)

    tl.store(out_ptr + row * N + offs, p, mask=mask)


@triton.jit
def _linear(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # out = x @ w.T + b,  x:(M,K) w:(N,K) b:(N,) out:(M,N)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        k_off = k + offs_k
        k_mask = k_off < K
        a = tl.load(x_ptr + offs_m[:, None] * K + k_off[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptr + offs_n[:, None] * K + k_off[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        M, K = x.shape
        N = self.hidden_size
        C = self.num_classes
        x = x.contiguous()

        # fc1 + relu
        h1 = torch.empty((M, N), device=x.device, dtype=torch.float32)
        grid1 = (triton.cdiv(M, 16), triton.cdiv(N, 32))
        _linear_relu[grid1](
            x, self.fc1.weight, self.fc1.bias, h1,
            M, N, K,
            BLOCK_M=16, BLOCK_N=32, BLOCK_K=32, num_warps=4,
        )

        # row softmax + hardtanh
        h2 = torch.empty((M, N), device=x.device, dtype=torch.float32)
        _row_softmax_hardtanh[(M,)](
            h1, h2, N, BLOCK_N=triton.next_power_of_2(N), num_warps=8,
        )

        # fc2
        out = torch.empty((M, C), device=x.device, dtype=torch.float32)
        grid2 = (triton.cdiv(M, 16), triton.cdiv(C, 8))
        _linear[grid2](
            h2, self.fc2.weight, self.fc2.bias, out,
            M, C, N,
            BLOCK_M=16, BLOCK_N=8, BLOCK_K=32, num_warps=4,
        )
        return out
