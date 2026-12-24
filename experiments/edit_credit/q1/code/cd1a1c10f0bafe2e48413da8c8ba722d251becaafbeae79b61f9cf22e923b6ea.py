import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(X, Out, N, dim2,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                              BLOCK_K: tl.constexpr):
    m = tl.arange(0, BLOCK_M)
    n = tl.arange(0, BLOCK_N)
    mask_n = n < N
    # Sum over the first two dims in 2D chunks: acc[m, n] = sum_k X[k, m, n]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for k in range(0, dim2, BLOCK_K):
        kk = k + tl.arange(0, BLOCK_K)
        ptr = X + (kk * dim2 + m)[:, None] * N + n[None, :]
        x = tl.load(ptr, mask=mask_n[None, :], other=0.0)
        acc += tl.sum(x, axis=0)
    # softmax over last dim (n)
    row_max = tl.max(acc, axis=1)
    e = tl.exp(acc - row_max[:, None])
    denom = tl.sum(e, axis=1)
    out = e / denom[:, None]
    # tril: keep where n <= m
    tril_mask = (n[None, :] <= m[:, None]) & mask_n[None, :]
    out = tl.where(tril_mask, out, 0.0)
    optr = Out + m[:, None] * N + n[None, :]
    tl.store(optr, out, mask=mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        out = torch.empty((x.shape[-2], x.shape[-1]), dtype=x.dtype, device=x.device)
        M, N = x.shape[-2], x.shape[-1]
        grid = (1,)
        _sum_softmax_tril_kernel[grid](
            x, out, N, x.shape[2],
            BLOCK_M=triton.next_power_of_2(M),
            BLOCK_N=triton.next_power_of_2(N),
            BLOCK_K=triton.next_power_of_2(x.shape[0] * x.shape[1]),
        )
        return out
