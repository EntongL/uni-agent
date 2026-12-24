import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_relu_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    # gelu (tanh approximation)
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    gelu = 0.5 * x * (1.0 + tl.math.tanh(inner))
    # relu
    y = tl.maximum(gelu, 0.0)
    tl.store(out_ptr + row * N + cols, y, mask=mask)


@triton.jit
def _linear_kernel(a_ptr, w_ptr, b_ptr, out_ptr, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    a_ptrs = a_ptr + (offs_m[:, None] * K) + tl.arange(0, BK)[None, :]
    w_ptrs = w_ptr + (tl.arange(0, BK)[:, None] * N) + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=n_mask[None, :], other=0.0)
        acc += tl.dot(a, w)
        a_ptrs += BK
        w_ptrs += BK * N

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    out_ptrs = out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        act = torch.empty_like(x)
        _gelu_relu_kernel[(M,)](x, act, N, BLOCK=N)
        w = self.linear.weight
        b = self.linear.bias
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM, BN, BK = 32, 32, 32
        grid = (tl.cdiv(M, BM) * tl.cdiv(N, BN),)
        _linear_kernel[grid](act, w, b, out, M, N, N,
                             BM=BM, BN=BN, BK=BK)
        return out
