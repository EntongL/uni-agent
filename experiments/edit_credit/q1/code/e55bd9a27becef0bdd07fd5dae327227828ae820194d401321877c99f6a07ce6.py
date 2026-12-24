import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _addmm_kernel(X, W, BIAS, OUT,
                   N, M,
                   BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    # OUT[n, m] = bias[m] + sum_k X[n, k] * W[m, k]
    # W is (M, N), we compute OUT = X @ W.T + bias
    pid = tl.program_id(0)
    n = pid
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    acc = tl.load(BIAS + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    for k0 in range(0, N, BLOCK_N):
        offs_k = k0 + tl.arange(0, BLOCK_N)
        mask_k = offs_k < N
        x = tl.load(X + n * N + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        w = tl.load(W + offs_m[:, None] * N + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(x[None, :] * w, axis=1)
    tl.store(OUT + n * M + offs_m, acc, mask=mask_m)


@triton.jit
def _avgpool_kernel(ADDMM, OUT,
                    B, C, Lout,
                    BLOCK_L: tl.constexpr, BLOCK_C: tl.constexpr):
    # input: ADDMM (B, C, L) where L = B * Lout (AdaptiveAvgPool1d over C dim)
    # out[b, c, o] = mean over input[b, c, :]
    # Each program handles one (b, o) tile across C.
    pid = tl.program_id(0)
    o = pid
    b = tl.program_id(1)
    in_len = B * Lout
    start = o * B
    end = start + B
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for l0 in range(start, end, BLOCK_L):
        offs_l = l0 + tl.arange(0, BLOCK_L)
        mask_l = offs_l < end
        vals = tl.load(ADDMM + b * C * in_len + offs_c[:, None] * in_len + offs_l[None, :],
                       mask=mask_c[:, None] & mask_l[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(vals, axis=1)
    out = acc / B
    tl.store(OUT + b * C * Lout + o * C + offs_c, out, mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, pool_kernel_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.pool_kernel_size = pool_kernel_size
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.bias = nn.Parameter(torch.randn(hidden_size))

    def forward(self, x, mat):
        B, N = x.shape  # B=batch(32), N=input_size(128)
        M = self.hidden_size  # 256
        Lout = self.output_size  # 64
        device = x.device

        addmm = torch.empty((B, M), device=device, dtype=x.dtype)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = min(128, N)
        _addmm_kernel[(B,)](x, self.weight, self.bias, addmm,
                            N, M, BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)

        out = torch.empty((B, M, Lout), device=device, dtype=x.dtype)
        BLOCK_L = min(128, B)
        BLOCK_C = triton.next_power_of_2(M)
        _avgpool_kernel[(Lout, B)](addmm, out, B, M, Lout,
                                   BLOCK_L=BLOCK_L, BLOCK_C=BLOCK_C)
        return out
