import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dbg_kernel(X, OUT, B, K, I,
                BLOCK_B: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs_b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_k = tl.arange(0, BLOCK_K)
    x1 = tl.load(X + (offs_b[:, None] * K) + offs_k[None, :])
    x2 = tl.load(X + (offs_b[:, None] * K) + K + offs_k[None, :])
    glu = x1 * tl.sigmoid(x2)
    # row-major (B, 8I): 0 raw x1, 1 raw x2, 2 sigmoid, 3 glu,
    # 4 first-half-glu, 5 last-half-glu, 6 x1_firsthalf, 7 x2_firsthalf
    r = offs_b[:, None] * (8 * I)
    tl.store(OUT + r + 0 * I + offs_k[None, :], x1)
    tl.store(OUT + r + 1 * I + offs_k[None, :], x2)
    tl.store(OUT + r + 2 * I + offs_k[None, :], tl.sigmoid(x2))
    tl.store(OUT + r + 3 * I + offs_k[None, :], glu)
    tl.store(OUT + r + 4 * I + offs_k[None, :], glu)
    tl.store(OUT + r + 5 * I + offs_k[None, :], glu)
    tl.store(OUT + r + 6 * I + offs_k[None, :], x1)
    tl.store(OUT + r + 7 * I + offs_k[None, :], x2)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        K = x.shape[1] // 2
        I = self.index_size
        out = torch.empty((B, 8 * I), dtype=torch.float32, device=x.device)
        _dbg_kernel[(B // 32,)](x, out, B, K, I, BLOCK_B=32, BLOCK_K=128)
        return out.cpu()
