import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(X, Out, B, L, sum_dim,
                              BLOCK_B: tl.constexpr, BLOCK_L: tl.constexpr):
    # X: (B, L) contiguous (2-D), already reduced over the non-last dims.
    # sum over last dim -> (B,), softmax over that, then broadcast back to (B, L)
    # and apply tril (row-major: keep where col <= row).
    pid = tl.program_id(0)
    b0 = pid * BLOCK_B
    b_end = tl.minimum(b0 + BLOCK_B, B)

    b_off = b0 + tl.arange(0, BLOCK_B)
    l_off = tl.arange(0, BLOCK_L)
    mask_b = b_off < b_end
    mask_l = l_off < L
    mask = mask_b[:, None] & mask_l[None, :]

    x = tl.load(X + b_off[:, None] * L + l_off[None, :], mask=mask, other=0.0)
    s = tl.sum(x, axis=1)  # (BLOCK_B,)
    s_max = tl.max(s)
    e = tl.exp(s - s_max)
    e_sum = tl.sum(e)
    p = e / e_sum  # (BLOCK_B,)  softmax

    # broadcast p to (BLOCK_B, BLOCK_L) and apply tril
    y = p[:, None]
    tril_mask = (l_off[None, :] <= b_off[:, None]) & mask
    y = tl.where(tril_mask, y, 0.0)

    tl.store(Out + b_off[:, None] * L + l_off[None, :], y, mask=mask)


@triton.jit
def _reduce_to_2d_kernel(X, Y, B, M, L,
                          BLOCK_M: tl.constexpr, BLOCK_L: tl.constexpr):
    # X: (B, M, L) contiguous.  Y: (B, L).  Y[b, l] = sum_m X[b, m, l].
    pid = tl.program_id(0)
    b0 = pid * BLOCK_M
    b_end = tl.minimum(b0 + BLOCK_M, B)
    m_off = tl.arange(0, BLOCK_M)
    l_off = tl.arange(0, BLOCK_L)
    mask_m = m_off < M
    mask_l = l_off < L
    mask = mask_m[None, :] & mask_l[:, None]
    ptr = X + b0 * M * L + m_off[None, :] * L + l_off[:, None]
    x = tl.load(ptr, mask=mask, other=0.0)
    y = tl.sum(x, axis=1)  # (BLOCK_L,)
    tl.store(Y + b0 * L + l_off, y, mask=mask_l)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if len(shape) == 3:
            B, M, L = shape
            reduced = torch.empty((B, L), device=x.device, dtype=torch.float32)
            out = torch.empty((B, L), device=x.device, dtype=torch.float32)
            BLOCK_M = 32
            BLOCK_L = 32
            _reduce_to_2d_kernel[(triton.cdiv(B, BLOCK_M),)](
                x, reduced, B, M, L,
                BLOCK_M=BLOCK_M, BLOCK_L=BLOCK_L,
            )
            _sum_softmax_tril_kernel[(triton.cdiv(B, 32),)](
                reduced, out, B, L, self.num_dims,
                BLOCK_B=32, BLOCK_L=32,
            )
            return out
        if len(shape) == 2:
            B, L = shape
            out = torch.empty((B, L), device=x.device, dtype=torch.float32)
            _sum_softmax_tril_kernel[(triton.cdiv(B, 32),)](
                x, out, B, L, self.num_dims,
                BLOCK_B=32, BLOCK_L=32,
            )
            return out
        x = torch.sum(x, dim=self.num_dims)
        x = torch.softmax(x, dim=-1)
        x = torch.tril(x)
        return x
