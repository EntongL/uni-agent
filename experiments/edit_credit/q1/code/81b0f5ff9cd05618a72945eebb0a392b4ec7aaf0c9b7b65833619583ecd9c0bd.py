import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_max_kernel(in_ptr, max_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    """Loop over rows (grid-stride); each row computes its max over all columns."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for r in range(pid, n_rows, nprog):
        row = r * n_cols
        m = -float("inf")
        for start in range(0, n_cols, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_cols
            vals = tl.load(in_ptr + row + offs, mask=mask, other=-float("inf"))
            m = tl.maximum(m, tl.max(vals, axis=0))
        tl.store(max_ptr + r, m)


@triton.jit
def _logsoftmax_kernel(in_ptr, max_ptr, out_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    """Loop over rows (grid-stride); each row computes sum(exp(x-max)) then writes."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for r in range(pid, n_rows, nprog):
        row = r * n_cols
        m = tl.load(max_ptr + r)
        s = 0.0
        for start in range(0, n_cols, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_cols
            vals = tl.load(in_ptr + row + offs, mask=mask, other=0.0)
            s += tl.sum(tl.exp(vals - m), axis=0)
        log_norm = m + tl.log(s)
        for start in range(0, n_cols, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_cols
            vals = tl.load(in_ptr + row + offs, mask=mask, other=0.0)
            out = vals - log_norm
            tl.store(out_ptr + row + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        output = torch.empty_like(x)
        row_max = torch.empty(n_rows, dtype=x.dtype, device=x.device)
        grid = (256,)
        _logsoftmax_max_kernel[grid](x, row_max, n_rows, n_cols, BLOCK_SIZE=4096)
        _logsoftmax_kernel[grid](x, row_max, output, n_rows, n_cols, BLOCK_SIZE=4096)
        return output
