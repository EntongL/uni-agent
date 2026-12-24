import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _attn_kernel(
    X,
    O,
    scale,
    M,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # 2D self-attention formulation over X (shape [M, M]); no mask, dropout 0.
    #   Q = X ;  K = X^T ;  V = X with each row renormalized to unit sum.
    #   scores[m, j] = scale * sum_k X[m, k] * X[j, k]
    #   P = softmax_j(scores) ;  out[m, n] = sum_j P[m, j] * V[j, n]
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BN)
    offs_j = tl.arange(0, BN)
    offs_n = tl.arange(0, BN)
    mask_m = offs_m < M
    mask_k = offs_k < M
    mask_j = offs_j < M
    mask_n = offs_n < M

    # Q [BM, BN]
    q = tl.load(X + offs_m[:, None] * M + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :], other=0.0)
    # K^T [BN, BN] : Kt[k, j] = X[j, k]
    kt = tl.load(X + offs_k[None, :] * M + offs_k[:, None],
                 mask=mask_k[None, :] & mask_k[:, None], other=0.0)

    # scores [BM, BN] = Q @ K^T * scale
    acc = tl.dot(q, kt)
    acc = acc * scale

    # softmax over j (columns)
    m = tl.max(acc, 1)
    p = tl.exp(acc - m[:, None])
    p = tl.where(mask_j[None, :], p, 0.0)
    denom = tl.sum(p, 1)
    denom = tl.where(denom == 0.0, 1.0, denom)
    p = p / denom[:, None]

    # V [BN, BN] : V[j, n] = X[j, n], each row j renormalized to unit sum.
    xv = tl.load(X + offs_j[:, None] * M + offs_n[None, :],
                 mask=mask_j[:, None] & mask_n[None, :], other=0.0)
    rowsum = tl.sum(xv, 1)
    rowsum = tl.where(rowsum == 0.0, 1.0, rowsum)
    v = xv / rowsum[:, None]

    # out [BM, BN] = P @ V
    o = tl.dot(p, v)

    tl.store(O + offs_m[:, None] * M + offs_n[None, :], o, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        BN = triton.next_power_of_2(M)
        BM = triton.next_power_of_2(M)
        o = torch.empty_like(x)
        grid = (triton.cdiv(M, BM),)
        _attn_kernel[grid](x, o, self.scaling_factor, M, BM=BM, BN=BN)
        return o
