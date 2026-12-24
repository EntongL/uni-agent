import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    M, N, K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each program handles one row m
    m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)

    # Sum over K for this row: result is (BLOCK_N,)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        # Load (BLOCK_N, BLOCK_K) tile: x[m, n, k]
        x = tl.load(x_ptr + m * N * K + offs_n[:, None] * K + offs_k[None, :],
                    mask=k_mask[None, :], other=0.0)
        acc += tl.sum(x, axis=1)  # (BLOCK_N,)

    # Softmax over N
    row_max = tl.max(acc, axis=0)
    exp = tl.exp(acc - row_max)
    row_sum = tl.sum(exp, axis=0)
    softmax = exp / row_sum

    # Tril: keep where n <= m
    tril_mask = offs_n <= m
    result = tl.where(tril_mask, softmax, 0.0)

    tl.store(out_ptr + m * N + offs_n, result, mask=offs_n < N)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (M,)
        _sum_softmax_tril_kernel[grid](
            x, out, M, N, K,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
