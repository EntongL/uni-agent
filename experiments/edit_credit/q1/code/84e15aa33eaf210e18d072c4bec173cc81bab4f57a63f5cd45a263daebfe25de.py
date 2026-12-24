import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _median_kernel(x_ptr, out_ptr, N, C, BLOCK_N: tl.constexpr):
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(x_ptr + offs * C + col, mask=mask, other=float('inf'))

    # Count-based median: for each element i, compute its rank.
    # rank[i] = number of elements strictly less than vals[i]
    #         + number of elements equal to vals[i] at positions j < i
    # For the median of 64 elements (even), we need elements at rank 31 and 32.
    #
    # 2D comparison: vals[:, None] vs vals[None, :]
    # less[i,j] = 1 if vals[j] < vals[i]
    # eq[i,j]   = 1 if vals[j] == vals[i]
    # less_count[i] = sum_j less[i,j]
    # For ties: we need a tiebreaker. Use index: among equal elements,
    # the one with smaller index gets lower rank.
    # rank[i] = less_count[i] + sum_j (eq[i,j] & (j < i))

    # Build 2D comparison matrix (BLOCK_N x BLOCK_N)
    # vals_col: (BLOCK_N, 1), vals_row: (1, BLOCK_N)
    vals_col = vals[:, None]  # (BLOCK_N, 1)
    vals_row = vals[None, :]  # (1, BLOCK_N)

    # less[i,j] = vals[j] < vals[i]  ->  vals_row < vals_col
    less = (vals_row < vals_col).to(tl.int32)  # (BLOCK_N, BLOCK_N): less[i,j]
    # eq[i,j] = vals[j] == vals[i]
    eq = (vals_row == vals_col).to(tl.int32)  # (BLOCK_N, BLOCK_N)

    # less_count[i] = sum over j of less[i,j]
    less_count = tl.sum(less, axis=1)  # (BLOCK_N,)

    # For tiebreaking: among equal elements, smaller index = lower rank
    # tie[i] = sum over j of (eq[i,j] & (j < i))
    # j < i: create index matrix
    idx = tl.arange(0, BLOCK_N)
    j_lt_i = (idx[None, :] < idx[:, None]).to(tl.int32)  # (BLOCK_N, BLOCK_N)
    tie = tl.sum(eq * j_lt_i, axis=1)  # (BLOCK_N,)

    rank = less_count + tie  # (BLOCK_N,)

    # For N=64: median = (element_at_rank_31 + element_at_rank_32) / 2
    # Find the element with rank 31 and rank 32
    is_rank_31 = (rank == 31)
    is_rank_32 = (rank == 32)

    lower_val = tl.sum(tl.where(is_rank_31, vals, 0.0))
    upper_val = tl.sum(tl.where(is_rank_32, vals, 0.0))

    med = (lower_val + upper_val) / 2.0
    tl.store(out_ptr + col, med)


class ModelNew(nn.Module):
    def __init__(self, pad, value):
        super().__init__()
        self.pad_left = pad[0]
        self.pad_right = pad[1]
        self.value = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C = x.shape
        total_cols = C + self.pad_left + self.pad_right
        out = torch.empty(total_cols, device=x.device, dtype=x.dtype)
        padded = torch.full((N, total_cols), self.value, device=x.device, dtype=x.dtype)
        padded[:, self.pad_left:self.pad_left + C] = x
        BLOCK_N = 64
        grid = (total_cols,)
        _median_kernel[grid](padded, out, N, total_cols, BLOCK_N=BLOCK_N)
        return out
