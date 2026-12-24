import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    N, M, K,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # x: (N, M, K); sum over dim K -> (N, M), softmax over M, then tril
    pid_n = tl.program_id(0)
    n = pid_n
    m = tl.arange(0, BLOCK_M)
    m_mask = m < M

    acc = tl.zeros((BLOCK_M,), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        k_mask = k < K
        tile = tl.load(x_ptr + n * M * K + m[:, None] * K + k[None, :],
                       mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.sum(tile, axis=1)

    row_max = tl.max(acc, axis=0)
    exp = tl.exp(acc - row_max)
    denom = tl.sum(exp, axis=0)
    softmax = exp / denom

    # tril: keep where m <= n
    result = tl.where(m <= n, softmax, 0.0)

    tl.store(out_ptr + n * M + m, result, mask=m_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        N, M, K = x.shape
        out = torch.empty((N, M), dtype=x.dtype, device=x.device)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_K = triton.next_power_of_2(K)
        grid = (N,)
        _sum_softmax_tril_kernel[grid](
            x, out, N, M, K,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
        )
        return out
