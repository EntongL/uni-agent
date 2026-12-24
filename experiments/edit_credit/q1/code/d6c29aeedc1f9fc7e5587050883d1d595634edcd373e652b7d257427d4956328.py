import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _sdpa_kernel(X, OUT, scaling_factor, N, BLOCK_N: tl.constexpr):
    # x: (B, N) with query = key = value = x  (single head, D = N)
    # out[b,i,:] = sum_j p[b,i,j] * x[b,j,:]
    # p[b,i,j] = softmax_j( scaling * (x[b,i,:] . x[b,j,:]) )
    #
    # Full rank-2 tile: Q = X tile (i rows, d cols), K = X tile (j rows, d cols).
    # score[i,j] = scaling * sum_d Q[i,d] * K[j,d]  ->  reduce over axis=1.
    # out[i,d] = sum_j p[i,j] * V[j,d]  ->  reduce over axis=1.
    b = tl.program_id(0)
    base = b * N

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    xq = tl.load(X + (base + offs) * N + offs[None, :],
                 mask=mask[:, None], other=0.0).to(tl.float32)   # (i, d)
    xk = tl.load(X + (base + offs) * N + offs[None, :],
                 mask=mask[:, None], other=0.0).to(tl.float32)   # (j, d)

    score = tl.sum(xq[:, None, :] * xk[None, :, :], axis=2) * scaling_factor  # (i, j)
    score = tl.where(mask[None, :], score, float("-inf"))

    m = tl.max(score, axis=1)                 # (i,)
    p = tl.exp(score - m[:, None])            # (i, j)
    p = tl.where(mask[None, :], p, 0.0)
    L = tl.sum(p, axis=1)                     # (i,)

    xv = tl.load(X + (base + offs) * N + offs[None, :],
                 mask=mask[:, None], other=0.0).to(tl.float32)   # (j, d)
    acc = tl.sum(p[:, :, None] * xv[None, :, :], axis=1)         # (i, d)
    out = (acc / L[:, None]).to(OUT.dtype.element_ty)

    tl.store(OUT + (base + offs) * N + offs[None, :], out, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = max(16, triton.next_power_of_2(N))
        _sdpa_kernel[(B,)](x, out, self.scaling_factor, N, BLOCK_N=BLOCK_N)
        return out
