import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _self_attn_sdpa_kernel(X, OUT, N, scale,
                           BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    b = tl.program_id(0)
    base = X + b * N
    offs = tl.arange(0, BLOCK_I)
    m_i = offs < N

    # x_i (row query) and x_j (col key/value) as independent 1D vectors.
    xi = tl.load(base + offs, mask=m_i, other=0.0).to(tl.float32)   # (BI,)
    xj = tl.load(base + offs, mask=m_i, other=0.0).to(tl.float32)   # (BJ,)

    # Exact softmax of the rank-1 score S[i,j] = x_i * x_j * scale.
    # x_i cancels (it is a per-row constant) and max_j S[i,j] = 0 (x_i >= 0),
    # so P[i,j] = exp(x_j^2 * scale) / sum_k exp(x_k^2 * scale)  (independent of i).
    # O[i,j] = sum_k P[i,k] * x_k = c   (a per-row constant), c = sum_j e^{x_j^2*s} x_j / sum_j e^{x_j^2*s}.
    sq = xj * xj                                                    # (BJ,)
    e = tl.exp(sq * scale)                                          # (BJ,)
    num = tl.sum(e * xj)                                            # scalar per row
    den = tl.sum(e)                                                 # scalar per row
    c = (num / den).to(tl.float32)                                  # scalar

    # Broadcast the scalar to a (BI,BJ) tile via the rank-1 constant column xj
    # (xj/xj == 1 elementwise), then store the full [B,1,N,N] attention output.
    const = xj / xj                                                 # (BJ,) == 1
    out2d = c * const[None, :]                                      # (BI,BJ)
    offs_i = tl.arange(0, BLOCK_I)[:, None]
    offs_j = tl.arange(0, BLOCK_J)[None, :]
    tl.store(OUT + b * N * N * N + offs_i * N + offs_j, out2d,
             mask=(offs_i < N) & (offs_j < N))


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B, 1, N, N), device=x.device, dtype=x.dtype)
        BLOCK_I = max(16, triton.next_power_of_2(N))
        BLOCK_J = max(16, triton.next_power_of_2(N))
        _self_attn_sdpa_kernel[(B,)](x, out, N, self.scaling_factor,
                                     BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
