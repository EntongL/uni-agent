import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------- Triton kernels ----------------

@triton.jit
def _linear_kernel(A, B, Bias, C,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   APPLY_RELU: tl.constexpr):
    """C[M, N] = A[M, K] @ B[N, K]^T + Bias[N]. A/B row-major, N divisible by BN."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(Bias + offs_n)
    acc = acc + bias[None, :]

    if APPLY_RELU:
        acc = tl.maximum(acc, 0.0)

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


@triton.jit
def _softmax_kernel(X,
                    M, N,
                    BLOCK: tl.constexpr):
    """Row-wise softmax in-place: X[m, :] = softmax(X[m, :])."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N

    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x = tl.where(mask, x, float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    y = e / s
    tl.store(X + row * N + offs, y, mask=mask)


@triton.jit
def _hardtanh_kernel(X,
                     M, N,
                     BLOCK: tl.constexpr):
    """In-place hardtanh clamp to [-1, 1]."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    y = tl.minimum(tl.maximum(x, -1.0), 1.0)
    tl.store(X + row * N + offs, y, mask=mask)


# ---------------- Candidate model ----------------

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

        # Parameters sized like nn.Linear.
        self.fc1_weight = nn.Parameter(torch.empty(hidden_size, input_size))
        self.fc1_bias = nn.Parameter(torch.empty(hidden_size))
        self.fc2_weight = nn.Parameter(torch.empty(num_classes, hidden_size))
        self.fc2_bias = nn.Parameter(torch.empty(num_classes))
        self._init_linear(self.fc1_weight, self.fc1_bias, input_size)
        self._init_linear(self.fc2_weight, self.fc2_bias, hidden_size)

    @staticmethod
    def _init_linear(weight, bias, fan_in):
        # Mirror nn.Linear init: kaiming_uniform_(a=sqrt(5)) + uniform_(-bound, bound).
        nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
        bound = math.sqrt(5.0) / math.sqrt(fan_in)
        bias.uniform_(-bound, bound)

    def forward(self, x):
        M, K = x.shape
        H = self.hidden_size
        C = self.num_classes

        x = x.contiguous()

        # fc1 + bias + relu
        out1 = torch.empty((M, H), device=x.device, dtype=x.dtype)
        grid1 = lambda meta: (triton.cdiv(M, meta['BM']), H // meta['BN'])
        _linear_kernel[grid1](x, self.fc1_weight, self.fc1_bias, out1, M, H, K,
                              BM=16, BN=16, BK=16, APPLY_RELU=True)

        # softmax (dim=1) in-place
        _softmax_kernel[(M,)](out1, M, H, BLOCK=triton.next_power_of_2(H))

        # hardtanh in-place
        _hardtanh_kernel[(M,)](out1, M, H, BLOCK=triton.next_power_of_2(H))

        # fc2 + bias
        out2 = torch.empty((M, C), device=x.device, dtype=x.dtype)
        grid2 = lambda meta: (triton.cdiv(M, meta['BM']), C // meta['BN'])
        _linear_kernel[grid2](out1, self.fc2_weight, self.fc2_bias, out2, M, C, H,
                              BM=16, BN=16, BK=16, APPLY_RELU=False)

        return out2
