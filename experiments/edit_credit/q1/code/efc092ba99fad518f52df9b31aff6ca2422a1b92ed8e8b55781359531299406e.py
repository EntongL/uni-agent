import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_kernel(X, OUT, scale,
                 D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    b = tl.program_id(0)
    mb = tl.program_id(1)

    offs_m = mb * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mm = offs_m < D
    mn = offs_n < D
    mmn = mm[:, None] & mn[None, :]

    Q = tl.load(X + (b * D + offs_m)[:, None] * D + offs_n[None, :],
                mask=mmn, other=0.0)
    K = tl.load(X + (b * D + offs_n)[:, None] * D + offs_m[None, :],
                mask=mmn, other=0.0)

    scores = tl.dot(Q, K)
    scores = scores * scale + scale * tl.sum(Q * Q, 1)[:, None]
    scores = tl.where(mmn, scores, float("-inf"))

    m_i = tl.max(scores, 1)
    p = tl.exp(scores - m_i[:, None])
    l_i = tl.sum(p, 1)
    V = tl.load(X + (b * D + offs_n)[:, None] * D + offs_m[None, :],
                mask=mmn, other=0.0)
    o = tl.dot(p, V) / l_i[:, None]
    tl.store(OUT + (b * D + offs_m)[:, None] * D + offs_n[None, :], o, mask=mmn)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, D = x.shape
        out = torch.empty_like(x)
        BM = min(64, triton.next_power_of_2(D))
        BN = min(64, triton.next_power_of_2(D))
        grid = (B, triton.cdiv(D, BM))
        _sdpa_kernel[grid](x, out, float(self.scaling_factor), D, BM, BN)
        return out
