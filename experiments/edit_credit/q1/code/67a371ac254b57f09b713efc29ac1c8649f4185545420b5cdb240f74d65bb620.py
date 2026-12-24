import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(X, Y, IDX, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xb = X + pid * N
    yb = Y + pid * N
    ib = IDX + pid * N

    # Load the row and apply erf elementwise.
    x = tl.load(xb + offs, mask=mask, other=float("-inf"))
    x = tl.erf(x)

    # Stable ascending sort of the values; the matching permutation gives the
    # original (row) index of each sorted element, exactly like torch.sort(dim=1).
    vals, idx = tl.sort(x, idx=offs, dim=0, descending=False)

    tl.store(yb + offs, vals, mask=mask)
    tl.store(ib + offs, idx.to(tl.int64), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        y = torch.empty_like(x)
        idx = torch.empty((M, N), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _erf_sort_kernel[(M,)](x, y, idx, N, BLOCK_SIZE=BLOCK_SIZE)
        return y, idx
