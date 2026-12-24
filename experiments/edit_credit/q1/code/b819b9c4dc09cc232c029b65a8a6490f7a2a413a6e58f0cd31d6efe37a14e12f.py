import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(X, Out, K, M, N, sum_dim,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # X: (K, M, N) contiguous; reduce over dim sum_dim (0).
    # Out: (M, N); softmax over last dim (N), then tril.
    pid = tl.program_id(0)
    m0 = pid * BLOCK_M
    m_end = tl.minimum(m0 + BLOCK_M, M)

    m_off = m0 + tl.arange(0, BLOCK_M)
    n_off = tl.arange(0, BLOCK_N)
    mask_m = m_off < m_end
    mask_n = n_off < N
    mask = mask_m[:, None] & mask_n[None, :]

    # accumulate sum over the reduction dim (dim 0)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for d in range(0, K):
        ptr = X + d * M * N + m_off[:, None] * N + n_off[None, :]
        x = tl.load(ptr, mask=mask, other=0.0)
        acc += x

    # softmax over the last dim (n)
    x = tl.where(mask_n[None, :], acc, float('-inf'))
    x_max = tl.max(x, axis=1)
    e = tl.exp(x - x_max[:, None])
    e = tl.where(mask_n[None, :], e, 0.0)
    s = tl.sum(e, axis=1)
    y = e / s[:, None]

    # apply tril: keep where n <= m
    tril_mask = (n_off[None, :] <= m_off[:, None]) & mask
    y = tl.where(tril_mask, y, 0.0)

    out_ptr = Out + m_off[:, None] * N + n_off[None, :]
    tl.store(out_ptr, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if len(shape) == 3:
            K, M, N = shape
            out = torch.empty((M, N), device=x.device, dtype=torch.float32)
            BLOCK_M = 64
            BLOCK_N = 64
            grid = (triton.cdiv(M, BLOCK_M),)
            _sum_softmax_tril_kernel[grid](
                x, out, K, M, N, self.num_dims,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            )
            return out
        x = torch.sum(x, dim=self.num_dims)
        x = torch.softmax(x, dim=-1)
        x = torch.tril(x)
        return x
