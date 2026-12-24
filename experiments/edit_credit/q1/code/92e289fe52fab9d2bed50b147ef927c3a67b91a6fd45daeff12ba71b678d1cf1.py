import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_kernel(
    X,
    O,
    scale,
    M,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # Scaled dot product attention, self-query with transposed key/value:
    #   Q = X ;  K = X^T ;  V = X^T ;  attn_mask = None ;  dropout 0 ;  scale = scale
    #   scores[m, j] = scale * sum_k X[m, k] * X[k, j]          (= X @ X)
    #   P[m, j]      = softmax_j(scores[m, j])
    #   out[m, n]    = sum_j P[m, j] * X[n, j]                  (= P @ X^T)
    # Implemented directly with loads/stores (no explicit transpose op).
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
    # K [BN, BN] : K[k, j] = X[k, j]
    k = tl.load(X + offs_k[:, None] * M + offs_j[None, :],
                mask=mask_k[:, None] & mask_j[None, :], other=0.0)

    # scores [BM, BN] = Q @ K^T * scale
    scores = tl.dot(q, tl.trans(k))
    scores = scores * scale

    # softmax over j (columns), no mask
    row_max = tl.max(scores, 1)
    row_max = tl.where(mask_m, row_max, float("-inf"))
    p = tl.exp(scores - row_max[:, None])
    p = tl.where(mask_j[None, :], p, 0.0)
    denom = tl.sum(p, 1)
    denom = tl.where(denom == 0.0, 1.0, denom)
    p = p / denom[:, None]

    # V [BN, BN] : V[j, n] = X[n, j]
    v = tl.load(X + offs_n[None, :] * M + offs_j[:, None],
                mask=mask_n[None, :] & mask_j[:, None], other=0.0)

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
        _sdpa_kernel[grid](x, o, self.scaling_factor, M, BM=BM, BN=BN)
        return o
