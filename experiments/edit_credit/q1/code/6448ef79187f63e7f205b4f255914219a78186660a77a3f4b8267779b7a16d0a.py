import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr,
                               M: tl.constexpr, N: tl.constexpr):
    # Select every element of x with column >= row (upper triangular, incl.
    # diagonal) and write it row-major to a 1-D output, exactly matching
    # torch.masked_select(x, torch.triu(torch.ones_like(x)) == 1).
    # Each selected element is stored once at its masked_select rank; no
    # unselected position is ever touched.
    i = tl.arange(0, M)[:, None]
    j = tl.arange(0, N)[None, :]
    sel = j >= i
    cnt = (N - i) - (N - j)          # within-row rank of selected columns
    before = N * i - (i * (i - 1)) // 2
    src = x_ptr + i * N + j
    dst = out_ptr + before + cnt
    tl.store(dst, tl.load(src, mask=sel, other=0), mask=sel)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        # upper-triangular element count: sum_{i=0}^{M-1} (N - i)
        total = M * N - M * (M - 1) // 2
        out = torch.empty((total,), dtype=x.dtype, device=x.device)
        _triu_masked_select_kernel[(1,)](x, out, M, N)
        return out
