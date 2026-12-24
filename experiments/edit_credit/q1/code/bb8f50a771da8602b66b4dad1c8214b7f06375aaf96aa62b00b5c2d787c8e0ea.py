import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(
    x_ptr,
    out_ptr,
    rows,
    dim,
    BLOCK: tl.constexpr,
):
    # A fixed grid of programs is launched; each program loops over rows using
    # tl.program_id(0) / tl.num_programs(0).  Each row has length `dim` and the
    # logsoftmax is computed along the row, then abs is applied.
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
        out = torch.empty_like(x)
        # logsoftmax is applied along axis 1.  The input is contiguous, so each
        # axis-1 slice (length = x.shape[1]) is itself a contiguous row.  Treat
        # the tensor as (rows, dim) where dim = x.shape[1] and rows = the
        # product of every other axis.  The kernel writes the result into the
        # same contiguous layout, so no permute/copy is needed.
        dim = x.shape[1]
        rows = x.numel() // dim
        xv = x.view(rows, dim)
        ov = out.view(rows, dim)
        BLOCK = 1024
        grid = (256,)
        _logsoftmax_abs_kernel[grid](xv, ov, rows, dim, BLOCK=BLOCK)
        return out
