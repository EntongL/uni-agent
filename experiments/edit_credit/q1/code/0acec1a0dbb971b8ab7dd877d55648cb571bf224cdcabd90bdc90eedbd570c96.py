import torch
import triton
import triton.language as tl


@triton.jit
def _max_sort_kernel(X, OUT_MAX, OUT_SORT,
                     M, N,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base = X + row * N
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    mx = tl.max(x)
    tl.store(OUT_MAX + row, mx)

    # exact descending order-preserving rank transform via stable rank
    # rank_desc[i] = count of j with (x[j] > x[i]) + count of j with (x[j]==x[i]) and j<i
    # stable rank preserves torch.sort stable tie order; scatter by rank_desc.
    # Build full comparison matrix over BLOCK_SIZE lanes.
    # x_col[i] = x[i], x_row[j] = x[j]
    x_col = tl.where(mask[None, :], x[:, None], float('-inf'))
    x_row = tl.where(mask[:, None], x[None, :], float('-inf'))
    # greater[j,i] = x[j] > x[i]
    greater = x_row > x_col
    # eq[j,i] = x[j] == x[i]
    eq = x_row == x_col
    # stable tie: j < i
    j_idx = tl.arange(0, BLOCK_SIZE)[None, :]
    i_idx = tl.arange(0, BLOCK_SIZE)[:, None]
    tie_before = (j_idx < i_idx)
    # rank_desc[i] = sum_j greater[j,i] + sum_j (eq[j,i] & tie_before[j,i])
    rank_desc = tl.sum(greater.to(tl.int32), 0) + tl.sum((eq & tie_before).to(tl.int32), 0)
    # rank_desc in [0, N). scatter: OUT_SORT[row, rank_desc[i]] = x[i]
    tl.store(OUT_SORT + row * N + rank_desc, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_inputs):
        super().__init__()
        self.num_inputs = num_inputs

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        max_value = torch.empty((M,), device=x.device, dtype=x.dtype)
        sorted_input = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _max_sort_kernel[(M,)](x, max_value, sorted_input, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return max_value, sorted_input
