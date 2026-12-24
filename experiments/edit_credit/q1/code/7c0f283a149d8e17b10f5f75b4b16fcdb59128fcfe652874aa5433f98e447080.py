import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, numel, scalar, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < numel
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    vals = vals + scalar

    # Mask out invalid positions for comparison purposes.
    # Use a very large negative value for invalid positions so they sort to the end.
    # Actually, we want them to NOT participate in sorting.
    # Set invalid positions to +inf so they get the highest rank.
    vals = tl.where(mask, vals, float('inf'))

    # 2D comparison approach:
    # rank[i] = number of valid j where (vals[j] < vals[i]) or (vals[j] == vals[i] and j < i)
    # Only count valid j (j < numel).

    vals_col = vals[:, None]   # (BLOCK, 1)
    vals_row = vals[None, :]   # (1, BLOCK)
    offs_col = offs[:, None]   # (BLOCK, 1)
    offs_row = offs[None, :]   # (1, BLOCK)
    mask_row = mask[None, :]   # (1, BLOCK) - valid j

    # less[i, j] = vals[j] < vals[i], only for valid j
    less = (vals_row < vals_col).to(tl.int32) * mask_row.to(tl.int32)
    # equal[i, j] = vals[j] == vals[i], only for valid j
    equal = (vals_row == vals_col).to(tl.int32) * mask_row.to(tl.int32)
    # j < i
    idx_lt = (offs_row < offs_col).to(tl.int32)

    # rank[i] = sum_j (less[i,j] + equal[i,j] * idx_lt[i,j])
    rank = tl.sum(less + equal * idx_lt, axis=1)  # (BLOCK,)

    # For valid i (i < numel), rank[i] is in [0, numel-1]
    # result[k] = vals[i] where rank[i] == k, for k in [0, numel-1]
    # Only match valid i
    mask_col = mask[:, None]  # (BLOCK, 1) - valid i

    # match[k, i] = (rank[i] == k) and valid[i]
    match = ((rank[None, :] == offs[:, None]).to(tl.float32)) * mask_col.to(tl.float32)
    # result[k] = sum_i match[k, i] * vals[i]
    result = tl.sum(match * vals[None, :], axis=1)  # (BLOCK,)

    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        numel = x.numel()
        BLOCK = 1
        while BLOCK < numel:
            BLOCK *= 2
        out = torch.empty(numel, dtype=x.dtype, device=x.device)
        _add_sort_kernel[(1,)](x, out, numel, self.scalar, BLOCK=BLOCK)
        return out
