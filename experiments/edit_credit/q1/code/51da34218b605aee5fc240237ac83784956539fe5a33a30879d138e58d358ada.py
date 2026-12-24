import torch
import triton
import triton.language as tl


@triton.jit
def _rowmax_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    row_max = tl.max(vals)
    tl.store(out_ptr + row * N + cols, tl.full([BLOCK_N], row_max, dtype=x_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _rowmax_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return torch.nonzero(out.squeeze(1) if N == 1 else out)
