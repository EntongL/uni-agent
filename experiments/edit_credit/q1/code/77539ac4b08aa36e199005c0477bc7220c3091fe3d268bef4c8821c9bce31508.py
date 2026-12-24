import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(X, Out, M, N, dim0, dim1, dim2,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    n = tl.arange(0, BLOCK_N)
    m = tl.arange(0, BLOCK_M)
    mask_n = n < N
    # sum over dim0 (rows) and dim1 (cols): x[m, n] = sum over d0,d1 of X[d0, d1, m, n]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for d0 in range(0, dim0):
        for d1 in range(0, dim1):
            ptr = X + ((d0 * dim1 + d1) * dim2) * N
            x = tl.load(ptr + m[:, None] * N + n[None, :],
                        mask=mask_n[None, :], other=0.0)
            acc += x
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
        dim0, dim1, dim2 = x.shape[0], x.shape[1], x.shape[2]
        M, N = x.shape[-2], x.shape[-1]
        grid = (1,)
        _sum_softmax_tril_kernel[grid](
            x, out, M, N, dim0, dim1, dim2,
            BLOCK_M=triton.next_power_of_2(M),
            BLOCK_N=triton.next_power_of_2(N),
        )
        return out
