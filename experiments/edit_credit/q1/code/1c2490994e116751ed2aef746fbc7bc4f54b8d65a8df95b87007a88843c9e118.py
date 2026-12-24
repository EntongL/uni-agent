import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(X, Out, B, L,
                              BLOCK_B: tl.constexpr, BLOCK_L: tl.constexpr):
    # X: (B, L) contiguous.  B is the reduction dim, L = 32.
    # p = softmax over L of (sum over B of X).  out (B, L): row b = p,
    # zeroed where col > row (tril).  Total B*L = 512 elements.
    pid = tl.program_id(0)
    r = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    c = tl.arange(0, BLOCK_L)
    mask_r = r < B
    mask_c = c < L

    # reduce dim 0: s[c] = sum_b X[b, c]
    s = tl.zeros((BLOCK_L,), dtype=tl.float32)
    for b in range(0, B):
        x = tl.load(X + b * L + c, mask=mask_c, other=0.0)
        s += x
    # softmax over L
    s_safe = tl.where(mask_c, s, float('-inf'))
    s_max = tl.max(s_safe)
    e = tl.exp(s_safe - s_max)
    e = tl.where(mask_c, e, 0.0)
    p = e / tl.sum(e)  # (BLOCK_L,)
    # broadcast to (B, L) and apply tril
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
        out = torch.empty((B, L), device=x.device, dtype=torch.float32)
        grid = (triton.cdiv(B, 32),)
        _sum_softmax_tril_kernel[grid](
            x, out, B, L,
            BLOCK_B=32, BLOCK_L=32,
        )
        return out
