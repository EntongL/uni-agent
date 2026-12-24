import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_nan_to_num_kernel(
    x_ptr,
    out_ptr,
    d0, d1, d2, d3,
    axis,
    D,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    rows = d0 * d1 * d2 * d3

    # stride between consecutive elements along the sort axis
    if axis == 0:
        stride = d1 * d2 * d3
    elif axis == 1:
        stride = d2 * d3
    elif axis == 2:
        stride = d3
    else:
        stride = 1

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D

    for row in range(pid, rows, nprog):
        # de-interleave the linear row index into 4D coords (i0,i1,i2,i3)
        i3 = row % d3
        t = row // d3
        i2 = t % d2
        t = t // d2
        i1 = t % d1
        i0 = t // d1

        # base offset of the row's first element: axis index forced to 0.
        full = i0 * d1 * d2 * d3 + i1 * d2 * d3 + i2 * d3 + i3
        if axis == 0:
            base = full - i0 * stride
        elif axis == 1:
            base = full - i1 * stride
        elif axis == 2:
            base = full - i2 * stride
        else:
            base = full - i3 * stride

        vals = tl.load(x_ptr + base + offs * stride, mask=mask, other=float("inf"))

        # rank[j] = number of positions i with vals[i] < vals[j]
        # (ascending rank of element j). For distinct values this is the
        # sorted position of element j. argsort output: out[rank[j]] = j.
        rank = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
        for j in tl.static_range(BLOCK_SIZE):
            vj = tl.load(x_ptr + base + j * stride, mask=(j < D), other=float("inf"))
            smaller = (vals < vj) & mask
            rank += tl.sum(smaller.to(tl.int32))

        # scatter: write index j (as int64) to output position rank[j]
        tl.store(out_ptr + base + rank * stride, offs.to(tl.int64), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, sort_axis):
        super().__init__()
        self.input_dim = input_dim
        self.sort_axis = sort_axis

    def forward(self, x):
        x = x.contiguous()
        nd = x.dim()
        if nd == 4:
            d0, d1, d2, d3 = x.shape
        elif nd == 3:
            d0, d1, d2 = x.shape
            d3 = 1
        else:
            d0, d1, d2, d3 = x.shape[0], x.shape[1], x.shape[2], 1
        D = x.shape[self.sort_axis]
        out = torch.empty_like(x, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(max(D, 1))
        _argsort_nan_to_num_kernel[(256,)](
            x, out, d0, d1, d2, d3, self.sort_axis, D, BLOCK_SIZE=BLOCK_SIZE
        )
        # torch.argsort returns int64; nan_to_num on an integer tensor is a no-op.
        out = torch.nan_to_num(out)
        return out
