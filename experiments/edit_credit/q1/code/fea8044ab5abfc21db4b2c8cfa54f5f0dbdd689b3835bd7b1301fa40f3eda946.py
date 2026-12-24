import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_kernel(X, Out, Idx,
                      HALF, K,
                      BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_idx = tl.load(Idx + offs_n)

    x_a = tl.load(X + offs_m[:, None] * HALF + offs_idx[None, :])
    x_b = tl.load(X + offs_m[:, None] * HALF + (HALF + offs_idx)[None, :])
    res = x_a * tl.sigmoid(x_b)
    tl.store(Out + offs_m[:, None] * K + offs_idx[None, :], res)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        x = x.contiguous()
        half = self.input_size // 2
        idx = self.index.contiguous()
        B = x.shape[0]
        K = self.index_size
        out = torch.empty((B, K), dtype=x.dtype, device=x.device)
        BLOCK_N = 128
        BLOCK_M = 16
        grid = (triton.cdiv(B, BLOCK_M), triton.cdiv(K, BLOCK_N))
        _glu_index_kernel[grid](x, out, idx, half, K,
                                BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
        return out
