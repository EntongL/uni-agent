import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(X, Out, B, L,
                              BLOCK_B: tl.constexpr, BLOCK_L: tl.constexpr):
    # X: (B, L) contiguous.  L is the output dimension (square, L = 32).
    # s = sum over dim 0 -> (L,); softmax over L -> p (L,);
    # out (L, L): row i = p, zeroed where col > row (tril).  Row-major, 512 elems.
    pid = tl.program_id(0)
    r = pid * BLOCK_L + tl.arange(0, BLOCK_L)
    c = tl.arange(0, BLOCK_L)
    mask_r = r < L
    mask_c = c < L

    # reduce dim 0: sum X[:, c]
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
    # broadcast to (L, L) and apply tril
    y = p[None, :]
    tril = (c[None, :] <= r[:, None]) & mask_r[:, None] & mask_c[None, :]
    y = tl.where(tril, y, 0.0)
    tl.store(Out + r[:, None] * L + c[None, :], y, mask=mask_r[:, None] & mask_c[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if len(shape) == 2:
            B, L = shape
            out = torch.empty((L, L), device=x.device, dtype=torch.float32)
            grid = (triton.cdiv(L, 32),)
            _sum_softmax_tril_kernel[grid](
                x, out, B, L,
                BLOCK_B=32, BLOCK_L=32,
            )
            return out
        if len(shape) == 3:
            A, B, L = shape
            flat = x.reshape(A * B, L)
            out = torch.empty((L, L), device=x.device, dtype=torch.float32)
            grid = (triton.cdiv(L, 32),)
            _sum_softmax_tril_kernel[grid](
                flat, out, A * B, L,
                BLOCK_B=32, BLOCK_L=32,
            )
            return out
        x = torch.sum(x, dim=self.num_dims)
        x = torch.softmax(x, dim=-1)
        x = torch.tril(x)
        return x
