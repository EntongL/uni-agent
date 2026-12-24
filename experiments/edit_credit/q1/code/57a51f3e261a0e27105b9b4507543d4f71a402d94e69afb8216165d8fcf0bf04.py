import torch
import triton
import triton.language as tl


@triton.jit
def _row_prefix_kernel(x_ptr, offs_ptr, n_offs_ptr,
                       M: tl.constexpr, N: tl.constexpr):
    # offs[r] = sum_{i<r} (N - i) = number of selected elements before row r.
    r = tl.arange(0, M)
    prefix = (N * r) - (r * (r - 1)) // 2
    tl.store(offs_ptr + r, prefix)
    total = N * (N + 1) // 2
    tl.store(n_offs_ptr, total)


@triton.jit
def _gather_upper_tri_kernel(x_ptr, offs_ptr, out_ptr,
                             M: tl.constexpr, N: tl.constexpr):
    # Each row r is contiguous in row-major x and contiguous in the 1-D output.
    r = tl.arange(0, M)
    base = tl.load(offs_ptr + r)
    n = N - r
    cols = tl.arange(0, N)
    valid = cols[None, :] < n[:, None]
    vals = tl.load(x_ptr + r[:, None] * N + cols[None, :], mask=valid, other=0)
    tl.store(out_ptr + base[:, None] + cols[None, :], vals, mask=valid)


def _launch(x, out, offs, n_offs):
    M = x.shape[0]
    N = x.shape[1]
    _row_prefix_kernel[(1,)](x, offs, n_offs, M, N)
    _gather_upper_tri_kernel[(1,)](x, offs, out, M, N)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        total = N * (N + 1) // 2
        out = torch.empty((total,), dtype=x.dtype, device=x.device)
        offs = torch.empty((M,), dtype=torch.int64, device=x.device)
        n_offs = torch.empty((1,), dtype=torch.int64, device=x.device)
        _launch(x, out, offs, n_offs)
        return out
