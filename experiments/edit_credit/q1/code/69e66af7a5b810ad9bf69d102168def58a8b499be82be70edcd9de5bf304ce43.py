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
    pid = tl.program_id(0)
    # x has shape [M, N, K]; sum over dim=K -> [M, N]
    m = pid
    # Accumulate sum over K
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_off = k0 + tl.arange(0, BLOCK_K)
        n_off = tl.arange(0, BLOCK_N)
        mask_k = k_off < K
        mask_n = n_off < N
        ptr = x_ptr + m * N * K + n_off[None, :] * K + k_off[:, None]
        x = tl.load(ptr, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.sum(x, axis=0)

    # softmax over dim=-1 (the N dim) of the summed [M, N]
    x_max = tl.max(acc)
    exp = tl.exp(acc - x_max)
    denom = tl.sum(exp)
    result = exp / denom

    # tril: zero out where column index > row index.
    # The summed tensor is [M, N]; dim=-1 is N. torch.tril on [M, N]
    # keeps i <= j where i is row (M) and j is column (N).
    n_idx = tl.arange(0, BLOCK_N)
    mask_tril = n_idx <= m
    result = tl.where(mask_tril, result, 0.0)

    out_off = n_idx
    mask_out = out_off < N
    tl.store(out_ptr + m * N + out_off, result, mask=mask_out)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        out = torch.empty_like(x)
        M, N, K = x.shape
        BLOCK_M = 1
        BLOCK_N = max(16, triton.next_power_of_2(N))
        BLOCK_K = max(16, triton.next_power_of_2(K))
        grid = (M,)
        _sum_softmax_tril_kernel[grid](
            x, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
