import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selfattn_kernel(X, O,
                     scale,
                     sb, sh, sf,
                     H,
                     BLOCK_H: tl.constexpr,
                     BLOCK_M: tl.constexpr):
    """Self-attention with q = k = v = x.  x is [B, H, H] with strides (sb, sh, sf)
    (row-major contiguous gives sb=H*H, sh=H, sf=1).  For each (batch b, query i):
        qk[i, j] = scale * sum_f x[b, i, f] * x[b, j, f]
        out[i, f] = sum_j softmax_j(qk[i, j]) * x[b, j, f]
    Output O is contiguous [B, H, H].
    """
    pid_m = tl.program_id(0)
    b = tl.program_id(1)

    i = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    f = tl.arange(0, BLOCK_H)

    base = b * sb
    qp = base + i[:, None] * sh + f[None, :] * sf
    q = tl.load(qp)  # [BLOCK_M, BLOCK_H]

    s_max = tl.full((1,), float("-inf"), tl.float32)
    s_sum = tl.zeros((1,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)

    for j in range(0, H):
        kj = tl.load(base + j * sh + f * sf)  # [BLOCK_H]
        qk = tl.sum(q * kj[None, :], axis=1) * scale  # [BLOCK_M]
        s_max = tl.maximum(s_max, tl.max(qk))
        p = tl.exp(qk - s_max)
        s_sum += tl.sum(p)
        acc += p[:, None] * kj[None, :]

    out = acc / s_sum  # [BLOCK_M, BLOCK_H]

    op = O + b * H * H + i[:, None] * H + f[None, :]
    tl.store(op, out.to(O.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, H = x.shape[0], x.shape[1]
        sb, sh, sf = x.stride()
        scale = self.scaling_factor
        out = torch.empty((B, H, H), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        grid = (H // BLOCK_M, B)
        _selfattn_kernel[grid](
            x, out,
            scale,
            sb, sh, sf,
            H,
            BLOCK_H=H,
            BLOCK_M=BLOCK_M,
        )
        return out
