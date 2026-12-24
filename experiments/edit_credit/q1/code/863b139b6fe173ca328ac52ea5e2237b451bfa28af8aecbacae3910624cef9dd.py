import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_kernel(
    X,          # [B, D] query == key == value
    OUT,        # [B, D]
    D,
    scale,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D_BLOCK: tl.constexpr,
):
    # Each program handles one query row (batch b).
    # X[b, k, d] = q[b,k,d] = k[b,k,d] = v[b,k,d]
    b = tl.program_id(0)

    offs_d = tl.arange(0, D_BLOCK)
    offs_k = tl.arange(0, BN)

    # Load query row q[b, d]  (D_BLOCK >= D, masked)
    q_ptr = X + b * D + offs_d
    q_mask = offs_d < D
    q = tl.load(q_ptr, mask=q_mask, other=0.0)

    m_i = tl.full([1], float("-inf"), tl.float32)
    l_i = tl.zeros([1], tl.float32)
    acc = tl.zeros([D_BLOCK], tl.float32)

    # Loop over key/value tiles. Full (unmasked) sequence of length D.
    for start in range(0, D, BN):
        offs = start + offs_k
        kmask = offs < D
        # k tile [BN, D_BLOCK]: key[b, offs, d]
        k_ptr = X + b * D + offs[:, None] * D + offs_d[None, :]
        k = tl.load(k_ptr, mask=kmask[:, None] & q_mask[None, :], other=0.0)
        # scores [BN] = scale * sum_d q[d]*k[offs,d]
        scores = tl.sum(q[None, :] * k, 1) * scale
        scores = tl.where(kmask, scores, float("-inf"))

        new_m = tl.maximum(m_i, tl.max(scores, 0))
        alpha = tl.exp(m_i - new_m)
        p = tl.exp(scores - new_m)
        psum = tl.sum(p, 0)

        # v tile [BN, D_BLOCK]: value[b, offs, d]
        v_ptr = X + b * D + offs[:, None] * D + offs_d[None, :]
        v = tl.load(v_ptr, mask=kmask[:, None] & q_mask[None, :], other=0.0)
        acc = acc * alpha + tl.sum(p[:, None] * v, 0)

        l_i = l_i * alpha + psum
        m_i = new_m

    acc = acc / l_i

    out_ptr = OUT + b * D + offs_d
    tl.store(out_ptr, acc, mask=q_mask)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, D = x.shape
        out = torch.empty_like(x)

        BM = 1
        BN = min(triton.next_power_of_2(D), 128)
        D_BLOCK = triton.next_power_of_2(D)
        if D_BLOCK < BN:
            D_BLOCK = BN

        grid = (B,)
        _sdpa_kernel[grid](
            x, out,
            D, self.scaling_factor,
            BM=BM, BN=BN, D_BLOCK=D_BLOCK,
        )
        return out
