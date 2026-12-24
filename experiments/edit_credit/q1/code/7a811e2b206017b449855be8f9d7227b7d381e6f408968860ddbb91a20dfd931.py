import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _addmm_kernel(X, W, BIAS, OUT,
                   N, M,
                   BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    # OUT[n, m] = bias[m] + sum_k X[n, k] * W[m, k]; W is (M, N)
    pid_m = tl.program_id(0)
    n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    x = tl.load(X + n * N + tl.arange(0, BLOCK_N))[None, :]
    w = tl.load(W + offs_m[:, None] * N + tl.arange(0, BLOCK_N)[None, :])
    acc = tl.dot(x, tl.trans(w)).to(tl.float32)
    bias = tl.load(BIAS + offs_m).to(tl.float32)
    tl.store(OUT + n * M + offs_m, (acc + bias)[0, :])


@triton.jit
def _avgpool_kernel(ADDMM, OUT,
                    B, C, Lout,
                    BLOCK_C: tl.constexpr):
    # ADDMM (B, C, L), L = B * Lout. out[b, c, o] = mean over ADDMM[b, c, o*B:(o+1)*B]
    o = tl.program_id(0)
    b = tl.program_id(1)
    in_len = B * Lout
    start = o * B
    end = start + B
    for c0 in range(0, C, BLOCK_C):
        cc = c0 + tl.arange(0, BLOCK_C)
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for l in range(start, end):
            vals = tl.load(ADDMM + b * C * in_len + cc * in_len + l).to(tl.float32)
            acc += vals
        tl.store(OUT + b * C * Lout + o * C + cc, acc / B)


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
        BLOCK_M = 64
        BLOCK_N = N  # 128, power of two
        _addmm_kernel[(triton.cdiv(M, BLOCK_M), B)](
            x, self.weight, self.bias, addmm,
            N, M, BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)

        out = torch.empty((B, M, Lout), device=device, dtype=x.dtype)
        BLOCK_C = 32
        _avgpool_kernel[(Lout, B)](addmm, out, B, M, Lout, BLOCK_C=BLOCK_C)
        return out
