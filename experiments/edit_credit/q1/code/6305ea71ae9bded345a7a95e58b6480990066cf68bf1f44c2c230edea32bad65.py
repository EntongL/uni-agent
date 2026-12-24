import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_kernel(
    x_ptr,
    buf_ptr,
    rows,
    n_in,
    C,
    BLOCK: tl.constexpr,
):
    # x is contiguous with shape (..., C, ...).  Move axis 1 (length C) to the
    # last position so each axis-1 slice becomes a contiguous row of length
    # n_in = x.numel() // C.  This explicit gather avoids any fragile
    # permute/copy on the output.
    num_progs = tl.num_programs(0)
    for i in range(tl.program_id(0), rows * n_in, num_progs * BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < rows * n_in
        r = offs // n_in
        j = offs % n_in
        c = j // n_in
        rest = j % n_in
        src = (r * C + c) * n_in + rest
        tl.store(buf_ptr + offs, tl.load(x_ptr + src, mask=mask), mask=mask)


@triton.jit
def _logsoftmax_abs_kernel(
    x_ptr,
    out_ptr,
    rows,
    dim,
    BLOCK: tl.constexpr,
):
    # Each program loops over rows (length `dim`) using
    # tl.program_id(0) / tl.num_programs(0).  The logsoftmax is computed along
    # the row, then abs is applied.
    num_progs = tl.num_programs(0)
    for row in range(tl.program_id(0), rows, num_progs):
        base = x_ptr + row * dim
        obase = out_ptr + row * dim

        # Pass 1: row max for numerical stability.
        m = float("-inf")
        for start in range(0, dim, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < dim
            x = tl.load(base + offs, mask=mask, other=float("-inf"))
            m = tl.maximum(m, tl.max(x, axis=0))

        # Pass 2: sum of exp(x - m).
        l = 0.0
        for start in range(0, dim, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < dim
            x = tl.load(base + offs, mask=mask, other=float("-inf"))
            l += tl.sum(tl.exp(x - m), axis=0)

        log_l = tl.log(l)

        # Pass 3: write out abs(x - m - log_l).
        for start in range(0, dim, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < dim
            x = tl.load(base + offs, mask=mask, other=float("-inf"))
            y = x - m - log_l
            tl.store(obase + offs, tl.abs(y), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        C = x.shape[1]
        n_in = x.numel() // C
        rows = n_in
        # (1) Move axis 1 to the last position: buf[r, j] = x[r, c, rest] where
        #     j = c * n_in + rest.  Each axis-1 slice is now a contiguous row.
        buf = torch.empty_like(x)
        _gather_kernel[(256,)](x, buf, rows, n_in, C, BLOCK=1024)
        # (2) logsoftmax along the last axis, then abs.
        out = torch.empty_like(x)
        _logsoftmax_abs_kernel[(256,)](buf, out, rows, n_in, BLOCK=1024)
        return out
