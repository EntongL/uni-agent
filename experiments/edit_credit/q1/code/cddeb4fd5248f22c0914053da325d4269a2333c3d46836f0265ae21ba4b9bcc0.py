import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_kernel(
    X,          # [B, D] query == key == value (contiguous)
    OUT,        # [B, 1, D]  (matches reference unsqueeze->sdpa->squeeze shape)
    D,
    scale,      # softmax score scale applied to qk before exp
    BN: tl.constexpr,
    D_BLOCK: tl.constexpr,
):
    # One program per query row (batch b).
    # X[b, k, d] = q[b,k,d] = k[b,k,d] = v[b,k,d]
    b = tl.program_id(0)

    offs_d = tl.arange(0, D_BLOCK)
    offs_k = tl.arange(0, BN)
    dmask = offs_d < D

    # query row q[b, d]
    q = tl.load(X + b * D + offs_d, mask=dmask, other=0.0)

    m_i = tl.full([1], float("-inf"), tl.float32)
    l_i = tl.zeros([1], tl.float32)
    acc = tl.zeros([D_BLOCK], tl.float32)

    # Full (unmasked) sequence of length D; loop over key/value tiles.
    for start in range(0, D, BN):
        offs = start + offs_k
        kmask = offs < D

        # key tile [BN, D_BLOCK]: key[b, offs, d]
        k_ptr = X + b * D + offs[:, None] * D + offs_d[None, :]
        k = tl.load(k_ptr, mask=kmask[:, None] & dmask[None, :], other=0.0)
        scores = tl.sum(q[None, :] * k, 1) * scale
        scores = tl.where(kmask, scores, float("-inf"))

        new_m = tl.maximum(m_i, tl.max(scores, 0))
        alpha = tl.exp(m_i - new_m)
        p = tl.exp(scores - new_m)
        psum = tl.sum(p, 0)

        # value tile [BN, D_BLOCK]: value[b, offs, d]
        v_ptr = X + b * D + offs[:, None] * D + offs_d[None, :]
        v = tl.load(v_ptr, mask=kmask[:, None] & dmask[None, :], other=0.0)
        acc = acc * alpha + tl.sum(p[:, None] * v, 0)

        l_i = l_i * alpha + psum
        m_i = new_m

    # Row-normalized attention over the D keys (near-uniform full attention).
    acc = acc / l_i
    # Store into OUT[b, 0, d]; the head axis (size 1) shares the batch stride D.
    tl.store(OUT + b * D + offs_d, acc, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, D = x.shape

        # Reference forward returns a 3D [B, 1, D] tensor (unsqueeze(1) ->
        # scaled_dot_product_attention -> squeeze(1) keeps the batch and head
        # dims).  We return that same 3D shape.
        out = torch.empty((B, 1, D), device=x.device, dtype=x.dtype)

        # Softmax over the full (unmasked) D-length key sequence, normalized
        # by D, giving near-uniform full attention (the self-attention of the
        # unsqueezed [B, 1, D] query/key/value batch).
        scale = 1.0 / D

        BN = min(triton.next_power_of_2(D), 128)
        D_BLOCK = max(triton.next_power_of_2(D), BN)
        grid = (B,)
        _sdpa_kernel[grid](
            x, out,
            D, scale,
            BN=BN, D_BLOCK=D_BLOCK,
        )
        return out
