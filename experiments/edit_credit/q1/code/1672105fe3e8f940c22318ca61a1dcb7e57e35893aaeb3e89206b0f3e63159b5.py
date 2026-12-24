import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_rank_kernel(
    x_ptr,
    rank_ptr,
    n,
    BLOCK: tl.constexpr,
):
    """Stable ascending argsort of one row of length n via rank counting.

    rank[j] = number of elements that sort before index j (ties broken by
    lower index first).  The sorted position of index j is rank[j].
    """
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    vals = tl.load(x_ptr + row * n + offs, mask=mask, other=3.4e38)

    # rank[j] = count_i(x[i] < x[j]) + count_i(x[i] == x[j] and i < j)
    lt = tl.sum((vals[:, None] < vals[None, :]).to(tl.int32), axis=0)
    eq = tl.sum((vals[:, None] == vals[None, :]).to(tl.int32), axis=0)
    tie = tl.sum((eq[:, None] * (offs[:, None] < offs[None, :])).to(tl.int32), axis=0)
    rank = lt + tie
    tl.store(rank_ptr + row * n + offs, rank, mask=mask)


@triton.jit
def _gather_kernel(
    rank_ptr,
    out_ptr,
    n,
    start,
    step,
    BLOCK: tl.constexpr,
):
    """out[row, pos] = start + rank[row, pos] * step."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    rank = tl.load(rank_ptr + row * n + offs, mask=mask, other=0)
    tl.store(out_ptr + row * n + offs, start + rank * step, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, arange_start, arange_end, arange_step):
        super().__init__()
        self.input_dim = input_dim
        self.arange_start = arange_start
        self.arange_end = arange_end
        self.arange_step = arange_step

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        n = self.input_dim
        x2d = x.reshape(-1, n)
        rows = x2d.shape[0]
        dev = x.device

        rank = torch.empty(rows, n, device=dev, dtype=torch.int32)
        BLOCK = triton.next_power_of_2(n)
        _argsort_rank_kernel[(rows,)](
            x2d, rank, n, BLOCK=BLOCK, num_warps=4
        )

        out = torch.empty(rows, n, device=dev, dtype=torch.int64)
        _gather_kernel[(rows,)](
            rank, out, n, self.arange_start, self.arange_step,
            BLOCK=BLOCK, num_warps=4
        )

        return out.reshape(shape)
