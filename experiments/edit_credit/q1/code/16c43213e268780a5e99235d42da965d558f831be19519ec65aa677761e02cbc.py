import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_rsqrt_kernel(X, Out, N, M, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    rm = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)
    m_mask = rm < N
    ptrs = X + rm[:, None] * M + rn[None, :]
    x = tl.load(ptrs, mask=m_mask[:, None], other=0.0)
    # F.normalize p=2 dim=1
    norm = tl.sqrt(tl.sum(x * x, axis=1) + 1e-12)
    x = x / norm[:, None]
    # rsqrt(x.pow(2).sum(1) + 1e-12) applied elementwise as in reference
    val = tl.sqrt(tl.sum(x * x, axis=1) + 1e-12)
    out = tl.math.rsqrt(val)
    tl.store(Out + rm, out, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, x):
        N = x.shape[0]
        M = self.embed_dim
        out = torch.empty((N,), device=x.device, dtype=x.dtype)
        BLOCK_M = 32
        BLOCK_N = triton.next_power_of_2(M)
        grid = (triton.cdiv(N, BLOCK_M),)
        _normalize_rsqrt_kernel[grid](x, out, N, M, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
