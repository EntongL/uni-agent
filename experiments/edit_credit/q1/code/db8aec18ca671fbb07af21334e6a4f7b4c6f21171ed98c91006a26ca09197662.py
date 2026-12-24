import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _sdpa_tile_kernel(X, OUT, scaling_factor, N, BLOCK_N: tl.constexpr):
    # x: (B, N) with query = key = value = x  (single head, D = N)
    # SDPA(q,k,v, scale) -> out[b,i,:] = sum_j p[b,i,j] * x[b,j,:]
    # p[b,i,j] = softmax_j( scaling * (x[b,i,:] . x[b,j,:]) )
    b = tl.program_id(0)
    base = b * N

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    # load the whole (BLOCK_N, BLOCK_N) token x feature tile for batch b
    Xptr = X + base * N
    x = tl.load(Xptr + offs[:, None] * N + offs[None, :],
                mask=mask[:, None] & mask[None, :], other=0.0).to(tl.float32)

    # score matrix S[i, j] = scaling * sum_d x[i,d] * x[j,d]
    S = tl.dot(x, tl.trans(x), input_precision="ieee") * scaling_factor
    S = tl.where(mask[None, :], S, float("-inf"))

    m = tl.max(S, axis=1)          # (BLOCK_N,)  row max over j
    p = tl.exp(S - m[:, None])     # (BLOCK_N, BLOCK_N)
    p = tl.where(mask[None, :], p, 0.0)
    L = tl.sum(p, axis=1)          # (BLOCK_N,)

    # out[i, d] = sum_j p[i, j] * x[j, d]
    acc = tl.dot(p, x, input_precision="ieee")
    out = acc / L[:, None]

    tl.store(OUT + base * N + offs[:, None] * N + offs[None, :],
             out.to(OUT.dtype.element_ty),
             mask=mask[:, None] & mask[None, :])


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
        _sdpa_tile_kernel[(B,)](x, out, self.scaling_factor, N, BLOCK_N=BLOCK_N)
        return out
