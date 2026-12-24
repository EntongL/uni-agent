import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_argmax_kernel(X, OUT, total_elems, BLOCK_SIZE: tl.constexpr):
    # single program global flat argmax (first occurrence of max)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    x = tl.load(X + offs, mask=mask, other=float('-inf'))
    max_val = tl.max(x)
    eq = (x == max_val) & mask
    # first index among equals: set non-max to a large sentinel, then min
    idx = tl.where(eq, offs, total_elems + 1)
    first_idx = tl.min(idx)
    tl.store(OUT, first_idx.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, squeeze_dims):
        super().__init__()
        self.squeeze_dims = squeeze_dims

    def forward(self, x):
        x_sq = torch.squeeze(x, dim=self.squeeze_dims)
        x_sq = x_sq.contiguous()
        total_elems = x_sq.numel()
        out = torch.empty((), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(total_elems)
        _squeeze_argmax_kernel[(1,)](x_sq, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out
