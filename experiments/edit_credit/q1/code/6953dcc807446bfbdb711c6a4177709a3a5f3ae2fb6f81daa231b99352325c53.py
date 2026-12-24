import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    N, M,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # x: (N, M) after summing over dim 2 of the original (16, 32, 64)
    # out: (N, M)
    pid_n = tl.program_id(0)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n < N

    # load the whole row (M is small, 64)
    m = tl.arange(0, BLOCK_M)
    m_mask = m < M
    row = tl.load(x_ptr + n[:, None] * M + m[None, :],
                  mask=n_mask[:, None] & m_mask[None, :], other=0.0)

    row_max = tl.max(row, axis=1)
    exp = tl.exp(row - row_max[:, None])
    denom = tl.sum(exp, axis=1)
    softmax = exp / denom[:, None]

    # tril: keep where m <= n
    tril_mask = m[None, :] <= n[:, None]
    result = tl.where(tril_mask, softmax, 0.0)

    tl.store(out_ptr + n[:, None] * M + m[None, :], result,
             mask=n_mask[:, None] & m_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x_sum = torch.sum(x, dim=self.num_dims)
        N, M = x_sum.shape
        out = torch.empty_like(x_sum)
        BLOCK_N = 16
        BLOCK_M = triton.next_power_of_2(M)
        grid = (triton.cdiv(N, BLOCK_N),)
        _sum_softmax_tril_kernel[grid](
            x_sum, out, N, M,
            BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M,
        )
        return out
