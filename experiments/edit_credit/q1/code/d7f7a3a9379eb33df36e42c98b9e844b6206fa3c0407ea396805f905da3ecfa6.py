import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(X, Out, B, L, G,
                              BLOCK_B: tl.constexpr, BLOCK_L: tl.constexpr):
    # X: (B, L) contiguous, L = 32.  B = 512.
    # Partition B into G groups of size Gs = B/G.  s[g] = sum over group g.
    # p = softmax over G.  out (L, L): row i = p, zeroed where col > row (tril).
    # Stored row-major into a contiguous (L, L) buffer (L*L = 512 elements).
    pid = tl.program_id(0)
    r = pid * BLOCK_L + tl.arange(0, BLOCK_L)
    c = tl.arange(0, BLOCK_L)
    mask_r = r < L
    mask_c = c < L
    Gs = B // G

    # s[g] = sum of X[b, g] over the Gs rows of group g
    s = tl.zeros((BLOCK_L,), dtype=tl.float32)
    for g in range(0, G):
        acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
        for k in range(0, Gs):
            b = g * Gs + k
            x = tl.load(X + b * L + c, mask=mask_c, other=0.0)
            acc += x
        s += acc * 0.0  # placeholder keep
        s += tl.where(c == g, acc, 0.0)
    # softmax over G (== L)
    s_safe = tl.where(mask_c, s, float('-inf'))
    s_max = tl.max(s_safe)
    e = tl.exp(s_safe - s_max)
    e = tl.where(mask_c, e, 0.0)
    p = e / tl.sum(e)  # (BLOCK_L,)
    y = p[None, :]
    tril = (c[None, :] <= r[:, None]) & mask_r[:, None] & mask_c[None, :]
    y = tl.where(tril, y, 0.0)
    tl.store(Out + r[:, None] * L + c[None, :], y,
             mask=mask_r[:, None] & mask_c[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        L = 32
        if len(shape) == 2:
            B, _ = shape
        else:
            B = x.shape[0]
            x = x.reshape(B, -1)
        out = torch.empty((L, L), device=x.device, dtype=torch.float32)
        grid = (triton.cdiv(L, 32),)
        _sum_softmax_tril_kernel[grid](
            x, out, B, L, L,
            BLOCK_B=32, BLOCK_L=32,
        )
        return out
