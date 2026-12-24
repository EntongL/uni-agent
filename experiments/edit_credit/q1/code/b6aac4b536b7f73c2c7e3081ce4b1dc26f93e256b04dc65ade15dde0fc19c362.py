import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu_kernel(A, B, Bias, Out, M, N, K,
                       stride_am, stride_ak,
                       stride_bn, stride_bk,
                       stride_om, stride_on,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                       BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
                       APPLY_RELU: tl.constexpr):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_bn[None, :] * stride_bn + offs_k[:, None] * stride_bk)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    bias = tl.load(Bias + offs_bn)
    acc = acc + bias[None, :]
    if APPLY_RELU:
        acc = tl.maximum(acc, 0.0)
    out_ptrs = Out + offs_am[:, None] * stride_om + offs_bn[None, :] * stride_on
    tl.store(out_ptrs, acc)


@triton.jit
def _row_softmax_kernel(X, M, N,
                        stride_xm, stride_xn,
                        BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    ptrs = X + row * stride_xm + offs * stride_xn
    x = tl.load(ptrs, mask=mask, other=float('-inf'))
    xmax = tl.max(x, axis=0)
    e = tl.exp(x - xmax)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    out = e / s
    tl.store(ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        # Mirror nn.Linear weight init (kaiming_uniform_, fan_in = in_features).
        self.fc1_weight = nn.Parameter(torch.empty(input_size, hidden_size))
        self.fc1_bias = nn.Parameter(torch.empty(hidden_size))
        nn.init.kaiming_uniform_(self.fc1_weight, a=math.sqrt(5))
        bound1 = 1.0 / math.sqrt(input_size)
        nn.init.uniform_(self.fc1_bias, -bound1, bound1)

        self.fc2_weight = nn.Parameter(torch.empty(hidden_size, num_classes))
        self.fc2_bias = nn.Parameter(torch.empty(num_classes))
        nn.init.kaiming_uniform_(self.fc2_weight, a=math.sqrt(5))
        bound2 = 1.0 / math.sqrt(hidden_size)
        nn.init.uniform_(self.fc2_bias, -bound2, bound2)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N1 = self.hidden_size
        N2 = self.num_classes
        H = self.fc1_weight
        B1 = self.fc1_bias
        W2 = self.fc2_weight
        B2 = self.fc2_bias

        h1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 32
        BK = 32
        grid1 = (triton.cdiv(M, BM) * triton.cdiv(N1, BN),)
        _gemm_relu_kernel[grid1](
            x, H, B1, h1, M, N1, K,
            x.stride(0), x.stride(1),
            H.stride(0), H.stride(1),
            h1.stride(0), h1.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, GROUP_M=8,
            APPLY_RELU=True,
        )

        # Softmax over the hidden dimension (dim=1). Power-of-two block.
        BN_S = 512
        grid_s = (M,)
        _row_softmax_kernel[grid_s](
            h1, M, N1,
            h1.stride(0), h1.stride(1),
            BLOCK_N=BN_S,
        )

        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        BM2 = 16
        BN2 = 16
        BK2 = 32
        grid2 = (triton.cdiv(M, BM2) * triton.cdiv(N2, BN2),)
        _gemm_relu_kernel[grid2](
            h1, W2, B2, out, M, N2, N1,
            h1.stride(0), h1.stride(1),
            W2.stride(0), W2.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BM2, BLOCK_N=BN2, BLOCK_K=BK2, GROUP_M=8,
            APPLY_RELU=False,
        )
        return out


def get_inputs():
    return [torch.randn(16, 784)]


def get_init_inputs():
    return [784, 500, 10]
