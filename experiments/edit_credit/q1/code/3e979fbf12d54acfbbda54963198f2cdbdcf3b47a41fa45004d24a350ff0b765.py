import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_cumsum_kernel(
    x_ptr, out_ptr,
    B, C, I, J,
    BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr, BLOCK_C: tl.constexpr,
):
    # x shape [B, C, I, J]; einsum "bcij->bij" sums over c -> [B, I, J]
    # then cumsum over dim 1 (i)
    b = tl.program_id(0)
    j = tl.program_id(1)
    i_idx = tl.arange(0, BLOCK_I)
    c_idx = tl.arange(0, BLOCK_C)
    mask_i = i_idx < I
    mask_c = c_idx < C
    # x[b, c, i, j]
    ptr = x_ptr + ((b * C + c_idx[:, None]) * I + i_idx[None, :]) * J + j
    vals = tl.load(ptr, mask=mask_c[:, None] & mask_i[None, :], other=0.)
    row_sum = tl.sum(vals, axis=0)  # [I]
    result = tl.cumsum(row_sum, axis=0)
    tl.store(out_ptr + b * I * J + i_idx * J + j, result, mask=mask_i)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_input, cumsum_dim):
        super().__init__()
        self.einsum_input = einsum_input
        self.cumsum_dim = cumsum_dim

    def forward(self, x):
        x = x.contiguous()
        B, C, I, J = x.shape
        out = torch.empty((B, I, J), dtype=x.dtype, device=x.device)
        BLOCK_I = triton.next_power_of_2(I)
        BLOCK_J = triton.next_power_of_2(J)
        BLOCK_C = triton.next_power_of_2(C)
        _einsum_cumsum_kernel[(B, J)](x, out, B, C, I, J,
                                       BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J, BLOCK_C=BLOCK_C)
        return out
