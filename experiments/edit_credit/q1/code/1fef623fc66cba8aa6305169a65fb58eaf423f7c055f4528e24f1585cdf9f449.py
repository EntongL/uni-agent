import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(x_ptr, out_ptr, M, N, K,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    # sum over dim=2 (K), producing (M, N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K):
        k = k0
        x = tl.load(x_ptr + offs_m[:, None] * N * K
                    + offs_n[None, :] * K + k,
                    mask=m_mask[:, None] & n_mask[None, :],
                    other=0.0)
        acc += x

    # softmax over last dim (N)
    row_max = tl.max(acc, axis=1)
    exp = tl.exp(acc - row_max[:, None])
    denom = tl.sum(exp, axis=1)
    result = exp / denom[:, None]

    # tril: zero out where col > row
    result = tl.where(offs_n[None, :] <= offs_m[:, None], result, 0.0)

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        M = shape[0]
        N = shape[1]
        K = shape[2]
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = ((M + BLOCK_M - 1) // BLOCK_M, (N + BLOCK_N - 1) // BLOCK_N)
        _sum_softmax_tril_kernel[grid](x, out, M, N, K,
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
