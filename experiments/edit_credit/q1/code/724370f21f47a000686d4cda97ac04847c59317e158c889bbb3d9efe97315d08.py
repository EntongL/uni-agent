import torch
import triton
import triton.language as tl


@triton.jit
def _max_nonzero_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    row_max = tl.max(vals)
    if row_max != 0:
        tl.store(out_ptr + row, row)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty(M, dtype=torch.int64, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _max_nonzero_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        rows = torch.nonzero(out)
        result = torch.stack([rows, torch.zeros_like(rows)], dim=1)
        return result
