import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # x shape: (M, N, K). Load full (BLOCK_M, BLOCK_N, BLOCK_K) and sum over K.
    # Since K=64, BLOCK_K=64 covers it in one shot.
    x = tl.load(x_ptr + offs_m[:, None, None] * N * K
                + offs_n[None, :, None] * K
                + offs_k[None, None, :],
                mask=(offs_m[:, None, None] < M)
                     & (offs_n[None, :, None] < N)
                     & (offs_k[None, None, :] < K),
                other=0.0)
    # Sum over K axis (axis=2)
    acc = tl.sum(x, axis=2)  # (BLOCK_M, BLOCK_N)

    # Softmax over N (last dim, axis=1)
    row_max = tl.max(acc, axis=1)  # (BLOCK_M,)
    exp = tl.exp(acc - row_max[:, None])
    row_sum = tl.sum(exp, axis=1)  # (BLOCK_M,)
    softmax = exp / row_sum[:, None]

    # Tril: keep where n <= m
    tril_mask = offs_n[None, :] <= offs_m[:, None]
    result = tl.where(tril_mask, softmax, 0.0)

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result,
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (M // BLOCK_M,)
        _sum_softmax_tril_kernel[grid](
            x, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
