import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(X, Out, W,
                  IN, K,
                  BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    # out[b, k] = sum_i x[b, i] * W[k, i]   (real matrix product, in Triton)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for k in range(0, IN, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        xblk = tl.load(X + offs_m[:, None] * IN + offs_k[None, :])
        wblk = tl.load(W + offs_n[:, None] * IN + offs_k[None, :])
        acc += tl.dot(xblk, tl.trans(wblk))
    tl.store(Out + offs_m[:, None] * K + offs_n[None, :], acc)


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
        K = self.index_size
        B = x.shape[0]
        W = self.glu.weight.contiguous()  # (K, input_size)
        out = torch.empty((B, K), dtype=x.dtype, device=x.device)
        BLOCK_N = 64
        BLOCK_M = 64
        BLOCK_K = 64
        grid = (triton.cdiv(B, BLOCK_M), triton.cdiv(K, BLOCK_N))
        _probe_kernel[grid](x, out, W, self.input_size, K,
                            BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out
