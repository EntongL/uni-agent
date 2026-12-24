import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selfattn_kernel(X, O,
                     scale,
                     H,
                     BLOCK_M: tl.constexpr,
                     BLOCK_H: tl.constexpr):
    """Self-attention with q = k = v = x, where x is a 2D tensor [B, H]
    (batch B, head dim H).  x[b, f] is treated as the single query/key/value
    vector of row b.  For each (batch b, query row i):
        qk[i, j] = scale * sum_f x[b, i, f] * x[b, j, f]
        out[i, f] = sum_j softmax_j(qk[i, j]) * x[b, j, f]
    Output O is contiguous [B, H, H].  Uses an online (flash-style) softmax so
    it never materialises the full [M, M] score matrix.
    """
    b = tl.program_id(0)
    i0 = tl.program_id(1) * BLOCK_M

    f = tl.arange(0, BLOCK_H)
    j0 = tl.arange(0, BLOCK_M)
    jf = i0 + j0

    Xb = X + b * H * H
    Oo = O + b * H * H

    # query block [BLOCK_M, BLOCK_H]
    q = tl.load(Xb + i0 * H + f[None, :])

    m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)

    for j in range(0, H):
        kj = tl.load(Xb + j * H + f)                      # [BLOCK_H]
        s = tl.sum(q * kj[None, :], axis=1) * scale        # [BLOCK_M]
        m_new = tl.maximum(m_i, s)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)                              # [BLOCK_M]
        l_i = l_i * alpha + p
        acc = acc * alpha[:, None] + p[:, None] * kj[None, :]
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(Oo + i0 * H + f[None, :], out.to(O.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, H = x.shape[0], x.shape[1]
        scale = float(self.scaling_factor)

        BLOCK_M = 16
        BLOCK_H = 1
        while BLOCK_H < H:
            BLOCK_H *= 2
        BM = BLOCK_M if H % BLOCK_M == 0 else 1
        grid = (B, triton.cdiv(H, BM))

        x = x.contiguous()
        out = torch.empty((B, H, H), device=x.device, dtype=x.dtype)
        _selfattn_kernel[grid](
            x, out,
            scale,
            H,
            BLOCK_M=BM,
            BLOCK_H=BLOCK_H,
        )
        return out
