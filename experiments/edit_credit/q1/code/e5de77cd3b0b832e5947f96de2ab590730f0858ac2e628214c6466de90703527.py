import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.math.tanh(x)
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _hardswish_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    relu6 = tl.maximum(tl.minimum(x + 3.0, 6.0), 0.0)
    y = x * relu6 / 6.0
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _gemv_kernel(A, B, C, bias, M, N, K,
                 BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_K: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = tl.arange(0, N)

    acc = tl.zeros((BLOCK_SIZE_M, N), dtype=A.dtype.element_ty)
    for k in range(0, K, BLOCK_SIZE_K):
        offs_k = k + tl.arange(0, BLOCK_SIZE_K)
        a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
        a = tl.load(a_ptrs)
        b_ptrs = B + offs_n[None, :] * K + offs_k[:, None]
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)

    b_row = tl.load(bias + offs_n)
    acc = acc + b_row[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.tanh = nn.Tanh()
        self.hardswish = nn.Hardswish()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.in_features
        x32 = x.to(torch.float32)
        W = self.linear.weight
        b = self.linear.bias

        t = torch.empty_like(x32)
        numel = x32.numel()
        _tanh_kernel[(triton.cdiv(numel, 1024),)](x32, t, numel, BLOCK_SIZE=1024)
        act = torch.empty_like(x32)
        _hardswish_kernel[(triton.cdiv(numel, 1024),)](t, act, numel, BLOCK_SIZE=1024)

        out = torch.empty((M, N), dtype=torch.float32, device=x32.device)
        BLOCK_SIZE_M = max(16, triton.next_power_of_2(M))
        BLOCK_SIZE_K = 16
        _gemv_kernel[(triton.cdiv(M, BLOCK_SIZE_M),)](
            act, W, out, b, M, N, K,
            BLOCK_SIZE_M=BLOCK_SIZE_M, BLOCK_SIZE_K=BLOCK_SIZE_K)

        return out.to(x.dtype)
