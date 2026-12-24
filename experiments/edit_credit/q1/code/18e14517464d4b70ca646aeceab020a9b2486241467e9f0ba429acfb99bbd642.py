import torch
import triton
import triton.language as tl


@triton.jit
def _compute_sorted(x_ptr, s_ptr, scalar, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    vals = tl.load(x_ptr + offs, mask=mask, other=float("inf")) + scalar
    s = tl.sort(vals, dim=0)
    tl.store(s_ptr + offs, s, mask=mask)


@triton.jit
def _scatter(x_ptr, s_ptr, out_ptr, scalar, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=float("inf")) + scalar
    s = tl.load(s_ptr + offs, mask=mask, other=float("-inf"))
    # rank of each input value = count of sorted values <= it (stable ordering)
    rank = tl.sum(tl.where(s[:, None] <= x[None, :], 1, 0), axis=0)
    tl.store(out_ptr + rank, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        n = x.numel()
        x_flat = x.reshape(-1)
        s = torch.empty_like(x_flat)
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = triton.next_power_of_2(max(1, n))
        _compute_sorted[(1,)](x_flat, s, self.scalar, n, BLOCK_SIZE=BLOCK_SIZE)
        _scatter[(1,)](x_flat, s, out, self.scalar, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
