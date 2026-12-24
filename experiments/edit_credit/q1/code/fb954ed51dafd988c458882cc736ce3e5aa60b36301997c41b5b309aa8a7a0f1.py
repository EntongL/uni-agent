import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_min_kernel(x_ptr, w_ptr, out_ptr,
                   K, N,
                   BLOCK_K: tl.constexpr,
                   BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    x_ptrs = x_ptr + row * K + offs_k
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs)  # [BLOCK_K]
        b = tl.load(w_ptrs)  # [BLOCK_N, BLOCK_K]
        acc += tl.sum(b * a[None, :], 1)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    mrow = tl.min(acc, 0)
    tl.store(out_ptr + row, mrow)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features))

    def forward(self, x):
        K = x.shape[1]
        N = self.weight.shape[1]
        M = x.shape[0]
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_K = 32
        BLOCK_N = 32
        grid = (M,)
        _mm_min_kernel[grid](x, self.weight, out, K, N,
                             BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N)
        return out
