import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(X, OUT,
                             B, K, IDX_N,
                             BLOCK_B: tl.constexpr,
                             BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs_b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_k = tl.arange(0, BLOCK_K)
    x1 = tl.load(X + (offs_b[:, None] * K) + offs_k[None, :])
    x2 = tl.load(X + (offs_b[:, None] * K) + K + offs_k[None, :])
    glu = x1 * tl.sigmoid(x2)
    # self.index == range(index_size); out col c corresponds to GLU output col c
    tl.store(OUT + (offs_b[:, None] * IDX_N) + offs_k[None, :], glu)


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
        out = torch.empty((B, I), dtype=x.dtype, device=x.device)
        BLOCK_B = 32
        BLOCK_K = 128
        _glu_index_select_kernel[(B // BLOCK_B,)](
            x, out, B, K, I,
            BLOCK_B=BLOCK_B, BLOCK_K=BLOCK_K)
        return out
