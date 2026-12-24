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
    # x shape: [M, N, K]; sum over dim=2 (K) -> [M, N]
    # then softmax over last dim (N), then tril
    m_idx = tl.program_id(0)
    if m_idx < M:
        offs_n = tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        n_mask = offs_n < N
        k_mask = offs_k < K

        # load [BLOCK_N, BLOCK_K] and sum along K
        ptrs = x_ptr + (m_idx * N) * K + offs_n[:, None] * K + offs_k[None, :]
        mask = n_mask[:, None] & k_mask[None, :]
        tile = tl.load(ptrs, mask=mask, other=0.0)
        row_sum = tl.sum(tile, axis=1)  # [BLOCK_N]

        # softmax over N
        row_max = tl.max(row_sum, axis=0)
        exp_vals = tl.exp(row_sum - row_max)
        denom = tl.sum(exp_vals, axis=0)
        softmax_vals = exp_vals / denom

        # tril: keep where n <= m
        tril_mask = offs_n <= m_idx
        result = tl.where(tril_mask, softmax_vals, 0.0)
        tl.store(out_ptr + m_idx * N + offs_n, result, mask=n_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        grid = (M,)
        _sum_softmax_tril_kernel[grid](
            x, out, M, N, K,
            BLOCK_N=N, BLOCK_K=K,
            num_warps=4,
        )
        return out
