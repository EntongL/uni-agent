import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    # Sum over dim 2 (size K) for each (m, n)
    # x shape: (M, N, K)
    # Accumulate sum along K
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_N):
        offs_k = k0 + tl.arange(0, BLOCK_N)
        k_mask = offs_k < K
        x = tl.load(x_ptr + (offs_m[:, None] * N + offs_n[None, :]) * K + offs_k[None, :],
                    mask=k_mask[None, :], other=0.0)
        acc += tl.sum(x, axis=1)

    # acc shape: (BLOCK_M, BLOCK_N) -- this is sum over K for each (m, n)
    # Now softmax over dim=-1 which is N (the last dim of the (M, N) result)
    row_max = tl.max(acc, axis=1)  # (BLOCK_M,)
    exp = tl.exp(acc - row_max[:, None])
    row_sum = tl.sum(exp, axis=1)  # (BLOCK_M,)
    softmax = exp / row_sum[:, None]

    # tril: keep where n <= m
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
        BLOCK_M = 32
        BLOCK_N = 64
        grid = (M // BLOCK_M,)
        _sum_softmax_tril_kernel[grid](
            x, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
