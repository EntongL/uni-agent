import torch
import triton
import triton.language as tl


@triton.jit
def _amin_minimum_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # Load the first element along the sorted dim (amin of the sorted row).
    x0 = tl.load(x_ptr + base, mask=mask & (offs == 0), other=float('inf'))
    # Load the full row.
    x = tl.load(x_ptr + base + offs, mask=mask, other=float('inf'))
    # torch.minimum(x, x0 broadcast over the dim).
    y = tl.minimum(x, x0)
    tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[self.dim]
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _amin_minimum_kernel[(x.shape[0],)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
