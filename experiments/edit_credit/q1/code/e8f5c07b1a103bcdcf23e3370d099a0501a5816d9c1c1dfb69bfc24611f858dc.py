import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_row(x_ptr, out_ptr, idx_ptr,
                  M, N,
                  BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = row * N

    x = tl.load(x_ptr + base + offs, mask=mask, other=float('inf'))
    v = tl.erf(x)

    # ascending sort of (value, position) pairs -> matches torch.sort(dim=1)
    v_sorted, idx_sorted = tl.sort((v, offs.to(tl.int32)), 0)

    tl.store(out_ptr + base + offs, v_sorted, mask=mask)
    tl.store(idx_ptr + base + offs, idx_sorted, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        idx = torch.empty((M, N), device=x.device, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _erf_sort_row[(M,)](x, out, idx, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out, idx
