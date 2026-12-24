import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(x_ptr, out_ptr, idx_ptr, M: tl.constexpr):
    # One program sorts one row of length M (power of two).
    # Values are sorted ascending with tl.sort; original positions (0..M-1)
    # are recovered stably by counting strictly-smaller values.
    row = tl.program_id(0)
    offs = tl.arange(0, M)
    base = row * M + offs

    x = tl.load(x_ptr + base)
    v = tl.math.erf(x)
    s = tl.sort(v)  # ascending sorted values

    # count strictly smaller values for each sorted element (stable rank)
    rank = tl.sum(tl.where(v[:, None] < s[None, :], 1, 0), axis=1)
    idx = rank.to(tl.int64)

    tl.store(out_ptr + base, s)
    tl.store(idx_ptr + base, idx)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, M = x.shape
        out = torch.empty_like(x)
        idx = torch.empty((B, M), dtype=torch.int64, device=x.device)
        _erf_sort_kernel[(B,)](x, out, idx, M=M)
        return out, idx
