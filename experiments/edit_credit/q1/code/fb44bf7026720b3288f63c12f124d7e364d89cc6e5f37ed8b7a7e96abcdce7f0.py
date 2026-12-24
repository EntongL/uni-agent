import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_argmax_kernel(X, OUT, total_elems, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # Load all elements in one block (tensor is small)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elems
    x_vals = tl.load(X + offsets, mask=mask, other=float('-inf'))
    # Find argmax: the index of the maximum value
    max_val = tl.max(x_vals, axis=0)
    # Argmax: first occurrence of max value
    # Create a mask where x_vals == max_val, then find the first True
    is_max = (x_vals == max_val) & mask
    # Use cumsum trick: first position where cumsum of is_max == 1
    # Simpler: multiply index by is_max, take min of non-zero...
    # Actually, let's use: argmax = sum of (offsets * is_max) where we only count first
    # Better approach: use tl.where with a running minimum
    # For small blocks, just do: argmax_idx = min(offsets where is_max is true)
    # We can do: set non-max to large value, then min
    large_val = total_elems + 1
    idx_where_max = tl.where(is_max, offsets.to(tl.int32), large_val)
    argmax_idx = tl.min(idx_where_max, axis=0)
    tl.store(OUT, argmax_idx)


class ModelNew(nn.Module):
    def __init__(self, squeeze_dims):
        super().__init__()
        self.squeeze_dims = squeeze_dims

    def forward(self, x):
        x_squeezed = torch.squeeze(x, dim=self.squeeze_dims)
        total_elems = x_squeezed.numel()
        # Next power of 2 for BLOCK_SIZE
        BLOCK_SIZE = triton.next_power_of_2(total_elems)
        out = torch.empty((), dtype=torch.int64, device=x.device)
        _squeeze_argmax_kernel[(1,)](x_squeezed, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out
