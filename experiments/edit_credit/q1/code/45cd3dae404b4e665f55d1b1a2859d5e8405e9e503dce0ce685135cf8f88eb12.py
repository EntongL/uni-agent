import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _qkv_attn_kernel(
    X,
    O,
    scale,
    M,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # One program handles a BLOCK of query rows (BM).  key = value = X.
    offs_m = tl.program_id(0) * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)

    mask_m = offs_m < M

    # Load query block: [BM, BN]
    X_ptrs = X + offs_m[:, None] * M + offs_n[None, :]
    q = tl.load(X_ptrs, mask=mask_m[:, None], other=0.0)

    # Load K^T block: [BN, BN]  (X^T[n, m] = X[m, n])
    Kt_ptrs = X + offs_m[None, :] * M + offs_n[:, None]
    kt = tl.load(Kt_ptrs, mask=mask_m[None, :], other=0.0)

    # scores[m, n] = sum_k q[m, k] * X[n, k] = q @ kt
    scores = tl.dot(q, kt) * scale

    # Mask columns beyond M (no causal / no attn_mask in reference).
    scores = tl.where(offs_n[None, :] < M, scores, float("-inf"))

    # Online softmax over columns n.
    m_new = tl.max(scores, 1)
    # guard fully-masked rows
    m_new = tl.where(mask_m, m_new, float("-inf"))
    p = tl.exp(scores - m_new[:, None])
    l = tl.sum(p, 1)
    l = tl.where(l == 0.0, 1.0, l)
    p = p / l[:, None]

    # Load V block: [BN, BN]
    V_ptrs = X + offs_n[:, None] * M + offs_n[None, :]
    v = tl.load(V_ptrs, mask=offs_n[:, None] < M, other=0.0)

    # out[m, n] = sum_j p[m, j] * v[j, n]
    out = tl.dot(p, v)

    out_ptrs = O + offs_m[:, None] * M + offs_n[None, :]
    tl.store(out_ptrs, out, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(M), 128)
        o = torch.empty_like(x)
        grid = (triton.cdiv(M, BM),)
        _qkv_attn_kernel[grid](x, o, self.scaling_factor, M, BM=BM, BN=BN)
        return o
