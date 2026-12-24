import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel(X, Other, Weight, Out, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, OUT: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    other = tl.load(Other + tl.arange(0, BLOCK_K), mask=tl.arange(0, BLOCK_K) < K, other=0.0)
    acc = tl.zeros((BLOCK_M, OUT), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        xv = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=(offs_m[:, None] < M) & (offs_n[None, :] < N), other=0.0)
        eqv = (xv[:, :, None] == other[None, None, :])
        mv = tl.max(tl.max(eqv, axis=2), axis=1).to(tl.float32)
        wv = tl.load(Weight + offs_n[:, None] * OUT + tl.arange(0, OUT)[None, :], mask=(offs_n[:, None] < N), other=0.0)
        acc += tl.dot(mv, wv)
    tl.store(Out + offs_m[:, None] * OUT + tl.arange(0, OUT)[None, :], acc, mask=(offs_m[:, None] < M))


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))
        self.other_size = other_size if isinstance(other_size, int) else other_size[0]
        self.out_size = matmul_size[1] if isinstance(matmul_size, (tuple, list)) else matmul_size

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        K = self.other_size
        OUT = self.out_size
        out = torch.empty((M, OUT), device=x.device, dtype=torch.float32)
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = ((M + BLOCK_M - 1) // BLOCK_M,)
        _kernel[grid](x, self.other, self.matmul_weight, out, M, N, K,
                      BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, OUT=OUT)
        return out
