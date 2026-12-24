import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_gemm_bias_kernel(X, W, BL, BB, Y,
                              M, N,
                              BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=X.dtype.element_ty)
    for m in tl.range(0, N, BLOCK_M):
        # X tile: (BLOCK_N, BLOCK_M) = X[n, m]
        xk = tl.load(X + offs_n[:, None] * N + (m + tl.arange(0, BLOCK_M))[None, :])
        s = tl.sigmoid(xk)
        # W tile: (BLOCK_N, BLOCK_M) = W[n, m]
        wk = tl.load(W + offs_n[:, None] * N + (m + tl.arange(0, BLOCK_M))[None, :])
        acc += s * wk

    linb = tl.load(BL + offs_n)
    outb = tl.load(BB + offs_n)
    res = acc + (linb + outb)[:, None]
    tl.store(Y + offs_n[:, None] * N + offs_m[None, :], res)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.weight = self.linear.weight
        self.linear_bias = self.linear.bias

    def forward(self, x):
        x = x.contiguous()
        N = self.input_size
        M = x.shape[0]
        Y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_N = 64
        BLOCK_M = 32
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(M, BLOCK_M))
        _sigmoid_gemm_bias_kernel[grid](x, self.weight, self.linear_bias, self.bias, Y,
                                        M, N, BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
        return Y
