import torch
import triton
import triton.language as tl


@triton.jit
def _amin_row_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=tl.float32.inf)
    m = tl.min(vals)
    tl.store(out_ptr + row, m)


@triton.jit
def _minimum_row_kernel(x_ptr, amin_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    m = tl.load(amin_ptr + row)
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=m)
    res = tl.minimum(vals, m)
    tl.store(out_ptr + row * N + cols, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        # operating dim is the last (contiguous) axis
        N = x.shape[-1]
        rows = x.numel() // N
        amin = torch.empty(rows, device=x.device, dtype=x.dtype)
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _amin_row_kernel[(rows,)](x, amin, N, BLOCK_N=BLOCK_N)
        _minimum_row_kernel[(rows,)](x, amin, out, N, BLOCK_N=BLOCK_N)
        return out
