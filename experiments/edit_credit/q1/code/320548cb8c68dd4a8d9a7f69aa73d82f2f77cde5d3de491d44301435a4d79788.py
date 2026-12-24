import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_kernel(x_ptr, y_ptr, total, BLOCK_SIZE: tl.constexpr):
    # Elementwise sigmoid over the whole (M*N) activation, tiled per program.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.sigmoid(x)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def _gemv_bias_kernel(s_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
                      M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, K: tl.constexpr):
    # GEMV over the K=64 inner dim (loop tiles with a static_range), no reduction op.
    #   out[m, n] = sum_k s[m, k] * w[n, k] + linbias[n] + bias[n]
    # where s = sigmoid(x), w = nn.Linear weight [N, N], linbias = nn.Linear bias, bias = self.bias.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    b_lin = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=s_ptr.dtype.element_ty)
    for k in tl.static_range(0, K):
        sm = tl.load(s_ptr + k + offs_m * N, mask=mask_m, other=0.0)
        wn = tl.load(w_ptr + k + offs_n * N, mask=mask_n, other=0.0)
        acc += sm[:, None] * wn[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc + b_lin[None, :] + bias[None, :],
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

        M = x.shape[0]
        N = self.inp
        total = M * N

        sig = torch.empty_like(x)
        _sigmoid_kernel[(triton.cdiv(total, 1024),)](x, sig, total, BLOCK_SIZE=1024)

        out = torch.empty_like(x)
        BM = max(1, min(32, triton.next_power_of_2(M)))
        BN = max(1, min(64, triton.next_power_of_2(N)))
        K = triton.next_power_of_2(N)
        _gemv_bias_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            sig, w, b_lin, bias, out, M, N, BLOCK_M=BM, BLOCK_N=BN, K=K)
        return out
