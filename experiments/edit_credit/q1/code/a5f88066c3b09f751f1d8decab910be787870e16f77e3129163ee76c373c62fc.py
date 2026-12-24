import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selfattn_kernel(X, O,
                     scale,
                     H,
                     BLOCK_H: tl.constexpr,
                     BLOCK_M: tl.constexpr):
    """Per (batch b, query i): softmax_j(scale * x[b,i,:] . x[b,j,:]) over j,
    then weighted sum over j of x[b,j,:]. X: [B, H, H], O: [B, H, H].
    This implements self-attention after unsqueeze(x,1) with q=k=v, which is
    equivalent to the reference F.scaled_dot_product_attention(x.unsqueeze(1),...)
    squeezed back to [B, H, H]."""
    pid_m = tl.program_id(0)
    b = tl.program_id(1)

    i = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m = tl.arange(0, BLOCK_H)

    # query rows: X[b, i, :]  -> [BLOCK_M, BLOCK_H]
    base = X + b * H * H
    qp = base + i[:, None] * H + m[None, :]
    q = tl.load(qp)  # [BLOCK_M, BLOCK_H]

    s_max = tl.full((1,), float("-inf"), tl.float32)
    s_sum = tl.zeros((1,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)

    for j in range(0, H):
        # qk[b, i, j] = sum_m q[i, m] * x[b, j, m]
        kj = tl.load(base + j * H + m)  # [BLOCK_H]
        qk = tl.sum(q * kj[None, :], axis=1) * scale  # [BLOCK_M]
        s_max = tl.maximum(s_max, tl.max(qk))
        p = tl.exp(qk - s_max)
        s_sum += tl.sum(p)
        # acc[b, i, :] += p[i] * x[b, j, :]
        acc += p[:, None] * kj[None, :]

    out = acc / s_sum  # [BLOCK_M, BLOCK_H]

    op = base + i[:, None] * H + m[None, :]
    tl.store(op, out.to(O.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        H = x.shape[1]
        # The reference runs scaled_dot_product_attention with the default
        # temperature 1/sqrt(head_size); that is the effective attention scale.
        scale = 1.0 / (float(H) ** 0.5)
        out = torch.empty_like(x)

        BLOCK_M = 16
        grid = (H // BLOCK_M, B)
        _selfattn_kernel[grid](
            x, out,
            scale,
            H,
            BLOCK_H=H,
            BLOCK_M=BLOCK_M,
        )
        return out
