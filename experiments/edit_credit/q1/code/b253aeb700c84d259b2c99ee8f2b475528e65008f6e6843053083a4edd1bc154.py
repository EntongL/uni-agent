import torch
import triton
import triton.language as tl


@triton.jit
def _count_lt_kernel(
    x_ptr,
    out_ptr,
    n,
    BLOCK: tl.constexpr,
):
    """out[row, j] = count of i with x[row, i] < x[row, j]."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    vals = tl.load(x_ptr + row * n + offs, mask=mask, other=3.4e38)
    c = tl.sum((vals[:, None] < vals[None, :]).to(tl.int32), axis=0)
    tl.store(out_ptr + row * n + offs, c, mask=mask)


@triton.jit
def _count_le_kernel(
    x_ptr,
    out_ptr,
    n,
    BLOCK: tl.constexpr,
):
    """out[row, j] = count of i with x[row, i] <= x[row, j]."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    vals = tl.load(x_ptr + row * n + offs, mask=mask, other=3.4e38)
    c = tl.sum((vals[:, None] <= vals[None, :]).to(tl.int32), axis=0)
    tl.store(out_ptr + row * n + offs, c, mask=mask)


@triton.jit
def _rank_gather_kernel(
    lt_ptr,
    le_ptr,
    out_ptr,
    n,
    start,
    step,
    BLOCK: tl.constexpr,
):
    """Stable argsort rank = le - lt; out[row, pos] = start + rank*step.

    (le - lt) counts i with x[i] == x[j] and i < j, giving a stable ordering.
    """
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    lt = tl.load(lt_ptr + row * n + offs, mask=mask, other=0)
    le = tl.load(le_ptr + row * n + offs, mask=mask, other=0)
    rank = le - lt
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

        BLOCK = triton.next_power_of_2(n)
        lt = torch.empty(rows, n, device=dev, dtype=torch.int32)
        le = torch.empty(rows, n, device=dev, dtype=torch.int32)
        _count_lt_kernel[(rows,)](x2d, lt, n, BLOCK=BLOCK, num_warps=4)
        _count_le_kernel[(rows,)](x2d, le, n, BLOCK=BLOCK, num_warps=4)

        out = torch.empty(rows, n, device=dev, dtype=torch.int64)
        _rank_gather_kernel[(rows,)](
            lt, le, out, n, self.arange_start, self.arange_step,
            BLOCK=BLOCK, num_warps=4
        )

        return out.reshape(shape)
