import torch
import triton
import triton.language as tl


@triton.jit
def _count_gt_kernel(
    x_ptr,
    out_ptr,
    n,
    BLOCK: tl.constexpr,
):
    """out[row, j] = count of i with x[row, i] > x[row, j]."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    vals = tl.load(x_ptr + row * n + offs, mask=mask, other=-3.4e38)
    c = tl.sum((vals[:, None] > vals[None, :]).to(tl.int32), axis=0)
    tl.store(out_ptr + row * n + offs, c, mask=mask)


@triton.jit
def _count_ge_kernel(
    x_ptr,
    out_ptr,
    n,
    BLOCK: tl.constexpr,
):
    """out[row, j] = count of i with x[row, i] >= x[row, j]."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    vals = tl.load(x_ptr + row * n + offs, mask=mask, other=-3.4e38)
    c = tl.sum((vals[:, None] >= vals[None, :]).to(tl.int32), axis=0)
    tl.store(out_ptr + row * n + offs, c, mask=mask)


@triton.jit
def _rank_gather_kernel(
    gt_ptr,
    ge_ptr,
    out_ptr,
    n,
    start,
    step,
    BLOCK: tl.constexpr,
):
    """Stable descending argsort rank = ge - gt; out[row, pos] = start + rank*step.

    (ge - gt) counts i with x[i] == x[j] and i < j, giving a stable ordering
    where larger values come first.
    """
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    gt = tl.load(gt_ptr + row * n + offs, mask=mask, other=0)
    ge = tl.load(ge_ptr + row * n + offs, mask=mask, other=0)
    rank = ge - gt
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
        gt = torch.empty(rows, n, device=dev, dtype=torch.int32)
        ge = torch.empty(rows, n, device=dev, dtype=torch.int32)
        _count_gt_kernel[(rows,)](x2d, gt, n, BLOCK=BLOCK, num_warps=4)
        _count_ge_kernel[(rows,)](x2d, ge, n, BLOCK=BLOCK, num_warps=4)

        out = torch.empty(rows, n, device=dev, dtype=torch.int64)
        _rank_gather_kernel[(rows,)](
            gt, ge, out, n, self.arange_start, self.arange_step,
            BLOCK=BLOCK, num_warps=4
        )

        return out.reshape(shape)
