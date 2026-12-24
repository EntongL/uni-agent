import torch
import triton
import triton.language as tl


@triton.jit
def _row_min_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    row_data = tl.load(x_ptr + row * N + cols, mask=mask, other=0)
    result = tl.minimum(row_data, tl.min(row_data, axis=0))
    tl.store(out_ptr + row * N + cols, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[self.dim]
        BLOCK_N = triton.next_power_of_2(N)
        _row_min_kernel[(x.shape[0],)](x, out, N, BLOCK_N=BLOCK_N)
        return out
