import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_argmax_kernel(X_ptr, OUT_ptr,
                           total_elems,
                           BLOCK_SIZE: tl.constexpr):
    # Single-program kernel: load all elements, find global argmax (flat index)
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    vals = tl.load(X_ptr + offs, mask=mask, other=float('-inf'))
    # argmax: index of max value (first occurrence)
    max_val = tl.max(vals)
    # Find first index where vals == max_val
    # Use a trick: create a mask where vals == max_val, then find the min index
    is_max = (vals == max_val) & mask
    # argmax = sum of (offs where is_max is true) * is_max ... no, that gives sum
    # Better: use tl.min of offs where is_max, but tl.min doesn't support conditional
    # Trick: set non-max positions to a large value, then take min
    big = total_elems + 1
    idx_vals = tl.where(is_max, offs, big)
    result_idx = tl.min(idx_vals)
    tl.store(OUT_ptr, result_idx)


class ModelNew(nn.Module):
    def __init__(self, squeeze_dims):
        super().__init__()
        self.squeeze_dims = squeeze_dims

    def forward(self, x):
        x_squeezed = torch.squeeze(x, dim=self.squeeze_dims)
        # Flatten to 1D for the kernel
        x_flat = x_squeezed.contiguous().view(-1)
        total_elems = x_flat.numel()
        out = torch.empty((), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(total_elems)
        _squeeze_argmax_kernel[(1,)](x_flat, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out
