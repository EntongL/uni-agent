import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_argmax_kernel(X, OUT, total_elems, BLOCK_SIZE: tl.constexpr):
    # Load all elements in one block (tensor is small)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elems
    x_vals = tl.load(X + offsets, mask=mask, other=float('-inf'))
    # Find global argmax (flat index of first occurrence of max)
    max_val = tl.max(x_vals, axis=0)
    is_max = (x_vals == max_val) & mask
    large_val = total_elems + 1
    idx_where_max = tl.where(is_max, offsets.to(tl.int64), large_val)
    argmax_idx = tl.min(idx_where_max, axis=0)
    tl.store(OUT, argmax_idx)


class ModelNew(nn.Module):
    def __init__(self, squeeze_dims):
        super().__init__()
        self.squeeze_dims = squeeze_dims

    def forward(self, x):
        # squeeze of size-1 dims doesn't change flat data layout or element count
        # so global argmax flat index is identical on original or squeezed tensor
        total_elems = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(total_elems)
        out = torch.empty((), dtype=torch.int64, device=x.device)
        _squeeze_argmax_kernel[(1,)](x, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out
