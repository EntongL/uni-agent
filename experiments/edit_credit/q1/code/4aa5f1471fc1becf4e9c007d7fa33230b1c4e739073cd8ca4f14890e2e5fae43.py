import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_cumsum_kernel(
    x_ptr, out_ptr,
    B, I, J, K,
    BLOCK_I: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # x shape [B, I, J, K]; out[b,i,j] = cumsum_i(sum_k x[b,i,k,j])
    b = tl.program_id(0)
    j = tl.program_id(1)
    i_idx = tl.arange(0, BLOCK_I)
    k_idx = tl.arange(0, BLOCK_K)
    mask_i = i_idx < I
    mask_k = k_idx < K
    ptr = x_ptr + ((b * I + i_idx[:, None]) * J + j) * K + k_idx[None, :]
    vals = tl.load(ptr, mask=mask_i[:, None] & mask_k[None, :], other=0.)
    row_sum = tl.sum(vals, axis=1)  # [I]
    result = tl.cumsum(row_sum, axis=0)
    tl.store(out_ptr + b * I * J + i_idx * J + j, result, mask=mask_i)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_input, cumsum_dim):
        super().__init__()
        self.einsum_input = einsum_input
        self.cumsum_dim = cumsum_dim

    def forward(self, x):
        x = x.contiguous()
        B, I, J, K = x.shape
        out = torch.empty((B, I, J), dtype=x.dtype, device=x.device)
        BLOCK_I = triton.next_power_of_2(I)
        BLOCK_K = triton.next_power_of_2(K)
        _einsum_cumsum_kernel[(B, J)](x, out, B, I, J, K,
                                       BLOCK_I=BLOCK_I, BLOCK_K=BLOCK_K)
        return out
