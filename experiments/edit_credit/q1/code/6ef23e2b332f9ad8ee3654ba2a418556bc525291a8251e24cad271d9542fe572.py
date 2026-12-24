import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(x_ptr, w1_ptr, b1_ptr, out_ptr,
                         M, N, K,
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
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w1_ptr + offs_k[:, None] * N + offs_n[None, :],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(x, w)

    b = tl.load(b1_ptr + offs_n, mask=n_mask, other=0.0)
    acc += b[None, :]
    acc = tl.maximum(acc, 0.0)

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _softmax_hardtanh_kernel(x_ptr, out_ptr, N,
                             BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    m_mask = offs_m < tl.num_programs(0) * BM  # full M
    m_mask = offs_m < tl.cdiv(tl.num_programs(0) * BM, BM) * BM
    # M is passed via N-independent; use a mask based on total rows.
    # We instead rely on BN covering N and mask rows with a scalar M.
    vals = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                   mask=(offs_n[None, :] < N), other=float('-inf'))
    mx = tl.max(vals, axis=1)
    exp = tl.exp(vals - mx[:, None])
    denom = tl.sum(exp, axis=1)
    res = exp / denom[:, None]
    res = tl.minimum(tl.maximum(res, -1.0), 1.0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], res,
             mask=(offs_n[None, :] < N))


@triton.jit
def _linear_kernel(a_ptr, w2_ptr, b2_ptr, out_ptr,
                   M, N, K,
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
        a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w2_ptr + offs_k[:, None] * N + offs_n[None, :],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(a, w)

    b = tl.load(b2_ptr + offs_n, mask=n_mask, other=0.0)
    acc += b[None, :]

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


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
        K = self.input_size
        N = self.hidden_size

        h = torch.empty((M, N), dtype=torch.float32, device=x.device)
        grid1 = (triton.cdiv(M, 32) * triton.cdiv(N, 64),)
        _linear_relu_kernel[grid1](
            x, self.w1, self.b1, h, M, N, K,
            BM=32, BN=64, BK=32, num_warps=4)

        sm = torch.empty((M, N), dtype=torch.float32, device=x.device)
        grid2 = (triton.cdiv(M, 16),)
        _softmax_hardtanh_kernel[grid2](
            h, sm, N, BM=16, BN=512, num_warps=4)

        out = torch.empty((M, self.num_classes), dtype=torch.float32, device=x.device)
        grid3 = (triton.cdiv(M, 32) * triton.cdiv(self.num_classes, 16),)
        _linear_kernel[grid3](
            sm, self.w2, self.b2, out, M, self.num_classes, N,
            BM=32, BN=16, BK=32, num_warps=4)

        return out
