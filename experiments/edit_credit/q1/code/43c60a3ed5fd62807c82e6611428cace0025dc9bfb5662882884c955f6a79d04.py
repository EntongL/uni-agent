import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _sdpa_flash_kernel(X, OUT, scaling_factor, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    b = tl.program_id(0)
    i = tl.program_id(1)
    base = b * N

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < N
    mask_n = offs_n < N

    # Xp[j, n] = feature vector of token j of batch b
    Xp = X + base * N
    Xi = Xp + offs_m[:, None] * N + offs_n[None, :]

    xi = tl.load(Xi, mask=mask_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
    xi_t = tl.trans(xi)

    m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)

    for j0 in tl.range(0, N, BLOCK_N):
        offs_j = j0 + offs_n
        xj = tl.load(Xp + offs_j[:, None] * N + offs_n[None, :],
                     mask=mask_n[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        s = tl.dot(xi_t, xj) * scaling_factor
        s = tl.where(mask_n[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p, xj)
        m_i = m_new

    out = acc / l_i[:, None]
    out = out.to(X.dtype.element_ty)
    tl.store(OUT + (base + offs_m) * N + offs_n[None, :], out, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty_like(x)
        BM = max(16, triton.next_power_of_2(N))
        BN = max(16, triton.next_power_of_2(N))
        _sdpa_flash_kernel[(B, B)](x, out, self.scaling_factor, N, BLOCK_M=BM, BLOCK_N=BN)
        return out
