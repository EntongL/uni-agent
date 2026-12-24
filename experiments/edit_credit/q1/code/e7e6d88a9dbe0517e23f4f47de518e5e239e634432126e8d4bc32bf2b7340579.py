import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_kernel(X, OUT, scale,
                 D: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    i = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    xi = tl.load(X + (b * D + i) * D + offs, mask=m, other=0.0)
    srow = tl.sum(xi * xi)

    s = tl.full([BLOCK], float("-inf"), tl.float32)
    for j in tl.range(0, D, BLOCK):
        offs_j = j + tl.arange(0, BLOCK)
        mj = offs_j < D
        xj = tl.load(X + (b * D + offs_j) * D + offs, mask=mj[:, None], other=0.0)
        scores = scale * (tl.sum(xj * xi[None, :], 1) + srow)
        scores = tl.where(mj, scores, float("-inf"))
        m_new = tl.maximum(s, scores)
        p = tl.exp(scores - m_new)
        alpha = tl.exp(s - m_new)
        alpha = tl.where(m, alpha, 0.0)
        l = tl.sum(p)
        out = tl.sum(p[:, None] * xj, 0) / l
        s = m_new
        tl.store(OUT + (b * D + i) * D + offs, out, mask=m)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, D = x.shape
        out = torch.empty_like(x)
        _sdpa_kernel[(B, D)](x, out, float(self.scaling_factor), D, triton.next_power_of_2(D))
        return out
