import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_kernel(x_ptr, y_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.sigmoid(x)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def _gemv_bias_kernel(s_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
                      M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    # s_ptrs[k, m] -> s[m, k] ; w_ptrs[k, n] -> w[n, k]
    s_ptrs = s_ptr + offs_k[:, None] + offs_m[None, :] * N
    w_ptrs = w_ptr + offs_k[:, None] + offs_n[None, :] * N

    s_val = tl.load(s_ptrs, mask=(offs_k[:, None] < N) & mask_m[None, :], other=0.0)
    w_val = tl.load(w_ptrs, mask=(offs_k[:, None] < N) & mask_n[None, :], other=0.0)
    acc = tl.sum(s_val * w_val, 0)

    b_lin = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc[None, :] + b_lin[None, :] + bias[None, :],
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.inp = input_size

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight.contiguous()
        b_lin = self.linear.bias
        bias = self.bias
        if b_lin is None:
            b_lin = torch.zeros_like(w[0])

        dev = x.device
        M = x.shape[0]
        N = self.inp
        total = M * N

        sig = torch.empty_like(x)
        _sigmoid_kernel[(triton.cdiv(total, 1024),)](x, sig, total, BLOCK_SIZE=1024)

        out = torch.empty_like(x)
        BM = max(1, min(32, triton.next_power_of_2(M)))
        BN = max(1, min(64, triton.next_power_of_2(N)))
        _gemv_bias_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            sig, w, b_lin, bias, out, M, N, BLOCK_M=BM, BLOCK_N=BN)
        return out
