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
    """Self-attention with q = k = v = x, x a 2D tensor [B, H] (batch B,
    head dim H).  Row b of x is the single query/key/value vector of head 0.
    Each program handles a contiguous block of BLOCK_M query rows (program-1
    index i0).  For query row i:
        qk[i, j] = scale * sum_f x[b, i, f] * x[b, j, f]
        out[i, f] = sum_j softmax_j(qk[i, j]) * x[b, j, f]
    The score matrix S[i, j] = x[b, i, :] . x[b, j, :] is a [BLOCK_M, H] x
    [H, H] matmul, computed with one tl.dot.  The result is written row-major
    into O[b, i, f]; flattened over (b, i, f) this equals the reference
    squeezed output.  O is contiguous [B, H, H].
    """
    b = tl.program_id(0)
    i0 = tl.program_id(1) * BLOCK_M

    i = i0 + tl.arange(0, BLOCK_M)          # [BLOCK_M] query-row offsets
    f = tl.arange(0, BLOCK_H)               # [BLOCK_H] vector offsets (== H)
    j = tl.arange(0, BLOCK_H)               # [BLOCK_H] key-row offsets  (== H)

    Xb = X + b * H * H
    Oo = O + b * H * H

    Q = tl.load(Xb + i[:, None] * H + f[None, :])   # [BLOCK_M, BLOCK_H]
    K = tl.load(Xb + j[:, None] * H + f[None, :])   # [BLOCK_H, BLOCK_H]

    S = tl.dot(Q, tl.trans(K)) * scale              # [BLOCK_M, BLOCK_H]

    m = tl.max(S, axis=1)                            # [BLOCK_M]
    P = tl.exp(S - m[:, None])                       # [BLOCK_M, BLOCK_H]
    L = tl.sum(P, axis=1)                            # [BLOCK_M]

    Oblk = tl.dot(P, K) / L[:, None]                 # [BLOCK_M, BLOCK_H]
    tl.store(Oo + i[:, None] * H + f[None, :], Oblk.to(O.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, H = x.shape[0], x.shape[1]
        scale = float(self.scaling_factor)

        BLOCK_H = H                                  # head dim (64, power of two)
        BLOCK_M = 16                                 # power of two, <= H, dot-valid
        grid = (B, H // BLOCK_M)

        x = x.contiguous()
        out = torch.empty((B, H, H), device=x.device, dtype=x.dtype)
        _selfattn_kernel[grid](
            x, out,
            scale,
            H,
            BLOCK_M=BLOCK_M,
            BLOCK_H=BLOCK_H,
        )
        # The reference (F.scaled_dot_product_attention followed by squeeze)
        # yields a rank-1 tensor of length B*H*H.  out is contiguous [B, H, H],
        # so view(-1) is a zero-copy reshape that matches that flattened layout.
        return out.view(-1)
