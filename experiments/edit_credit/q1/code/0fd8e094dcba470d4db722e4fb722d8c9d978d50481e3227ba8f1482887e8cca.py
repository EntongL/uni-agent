import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _qk_kernel(x_ptr, qk_ptr, scale, L, BLOCK_L: tl.constexpr):
    # qk[b,j,i] = scale * dot(x[b,j,:], x[b,i,:]); x is [B, L]
    b = tl.program_id(0)
    x_b = x_ptr + b * L
    x_row = tl.load(x_b + tl.arange(0, BLOCK_L))  # [L]
    offs_j = tl.arange(0, BLOCK_L)
    offs_i = tl.arange(0, BLOCK_L)
    X = tl.load(x_b + offs_i[:, None])  # [L,1]
    Xq = tl.load(x_b + offs_j[None, :])  # [1,L]
    qk = scale * (Xq @ tl.trans(X))  # [L,L]
    qk_b = qk_ptr + b * L * L
    tl.store(qk_b + offs_j[:, None] * L + offs_i[None, :], qk)


@triton.jit
def _out_kernel(x_ptr, qk_ptr, out_ptr, L, BLOCK_L: tl.constexpr):
    b = tl.program_id(0)
    offs_j = tl.arange(0, BLOCK_L)
    offs_i = tl.arange(0, BLOCK_L)
    qk_b = qk_ptr + b * L * L
    p = tl.load(qk_b + offs_j[:, None] * L + offs_i[None, :])  # [L,L]
    m = tl.max(p, 1)  # [L]
    pexp = tl.exp(p - m[:, None])  # [L,L]
    l = tl.sum(pexp, 1)  # [L]
    pexp = pexp / l[:, None]  # [L,L]
    v = tl.load(x_ptr + b * L + offs_i[:, None])  # [L,1]
    out = pexp @ v  # [L,1]
    tl.store(out_ptr + b * L + offs_j, tl.reshape(out, (BLOCK_L,)))


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, L = x.shape
        BLOCK_L = max(16, triton.next_power_of_2(L))
        qk = torch.empty((B, L, L), device=x.device, dtype=x.dtype)
        out = torch.empty_like(x)
        _qk_kernel[(B,)](x, qk, self.scaling_factor, L, BLOCK_L=BLOCK_L)
        _out_kernel[(B,)](x, qk, out, L, BLOCK_L=BLOCK_L)
        return out
