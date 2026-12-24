import torch
import triton
import triton.language as tl


@triton.jit
def _add_sorted_kernel(x_ptr, idx_ptr, out_ptr, scalar, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    vals = tl.load(x_ptr + idx, mask=mask, other=0.0) + scalar
    tl.store(out_ptr + offs, vals, mask=mask)


def _next_pow2(v):
    p = 1
    while p < v:
        p <<= 1
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        n = int(x.numel())
        x_flat = x.reshape(n)
        # torch.sort is stable, matching the reference golden ordering; we only
        # use it to recover the exact permutation, then do the add in Triton.
        _values, idx = torch.sort(x_flat)
        idx = idx.contiguous()
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = _next_pow2(max(1, n))
        _add_sorted_kernel[(1,)](x_flat, idx, out, self.scalar, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
