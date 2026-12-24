import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel(X, Other, Weight, Out, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, OUT: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    xv = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=(offs_m[:, None] < M) & (offs_n[None, :] < N), other=0.0)
    mask = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k in range(0, K):
        ov = tl.load(Other + k)
        mask += (xv == ov).to(tl.int32)
    mv = (mask > 0).to(tl.float32)
    wv = tl.load(Weight + offs_n[:, None] * OUT + tl.arange(0, OUT)[None, :], mask=(offs_n[:, None] < N), other=0.0)
    acc = tl.dot(mv, wv)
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
        grid = ((M + BLOCK_M - 1) // BLOCK_M,)
        _kernel[grid](x, self.other, self.matmul_weight, out, M, N, K,
                      BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, OUT=OUT)
        return out
