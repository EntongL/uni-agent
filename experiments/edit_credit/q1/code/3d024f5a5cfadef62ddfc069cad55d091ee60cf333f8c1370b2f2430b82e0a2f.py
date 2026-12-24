import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_rsqrt_kernel(X, Out, N, M, eps, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < M
    x = tl.load(X + row * M + cols, mask=mask, other=0.0)
    nrm = tl.sqrt(tl.sum(x * x, axis=0) + eps)
    x = x / nrm
    out = tl.rsqrt(tl.sum(x * x, axis=0) + eps)
    tl.store(Out + row * M + cols, x * out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, M = x.shape
        BLOCK_N = triton.next_power_of_2(M)
        _normalize_rsqrt_kernel[(N,)](
            x, out, N, M, 1e-12,
            BLOCK_M=BLOCK_N, BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
