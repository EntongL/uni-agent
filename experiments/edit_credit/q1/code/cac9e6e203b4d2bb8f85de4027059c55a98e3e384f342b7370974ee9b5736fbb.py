import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_kernel(
    x_ptr,
    out_ptr,
    arange_start,
    arange_step,
    n,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * n
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(base + offs, mask=mask, other=float("inf"))

    # Stable argsort: rank[i] = #j with x[j] < x[i] + #j with x[j]==x[i] and j<i.
    # Iterate: for each j, every i with x[i] > x[j] gains +1; every i with
    # x[i]==x[j] and i>j gains +1 (so equal values keep index order).
    rank = tl.zeros([BLOCK], dtype=tl.int32)
    for j in range(0, n):
        xj = tl.load(base + j)
        greater = (x > xj) & mask
        equal_after = (x == xj) & (offs > j)
        rank += tl.where(greater | equal_after, 1, 0)

    # Scatter: out[rank[i]] = arange value at position i.
    idx = tl.where(mask, rank, 0)
    vals = arange_start + offs * arange_step
    tl.store(out_ptr + row * n + idx, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, arange_start, arange_end, arange_step):
        super().__init__()
        self.arange_start = arange_start
        self.arange_end = arange_end
        self.arange_step = arange_step

    def forward(self, x):
        shape = x.shape
        last = shape[-1]
        row_count = x.numel() // last
        x2d = x.reshape(row_count, last)
        out = torch.empty_like(x2d)
        BLOCK = triton.next_power_of_2(last)
        grid = (row_count,)
        _argsort_kernel[grid](
            x2d,
            out,
            self.arange_start,
            self.arange_step,
            last,
            BLOCK=BLOCK,
        )
        return out.reshape(shape)
